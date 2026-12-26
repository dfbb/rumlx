use std::str::FromStr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{FromRequest, Multipart, Path, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64_STD, URL_SAFE as BASE64_URL};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use rumlx_core::ModelKind;
use serde_json::{Value, json};
use tokio::sync::watch;

use crate::MAX_BODY_LIMIT_BYTES;
use crate::api::{VerifiedLoopbackRestore, error_response};
use crate::supervisor::{CtlError, Supervisor};

/// `ANY /proxy/{kind}/{*path}` — streaming same-origin reverse proxy to the running worker.
pub async fn proxy_handler(
    State(sup): State<Arc<Supervisor>>,
    Path((kind_str, tail)): Path<(String, String)>,
    req: Request,
) -> Response {
    proxy_dispatch(sup, &kind_str, &tail, req).await
}

/// `ANY /proxy/{kind}` — root proxy handler.
pub async fn proxy_root_handler(
    State(sup): State<Arc<Supervisor>>,
    Path(kind_str): Path<String>,
    req: Request,
) -> Response {
    proxy_dispatch(sup, &kind_str, "", req).await
}

async fn proxy_dispatch(
    sup: Arc<Supervisor>,
    kind_str: &str,
    tail: &str,
    mut req: Request,
) -> Response {
    let kind = match ModelKind::from_str(kind_str) {
        Ok(k) => k,
        Err(_) => return error_response(CtlError::InvalidModelKind(kind_str.to_string())),
    };

    // Defense-in-depth (`1B`): restore proxy requests MUST have passed the outer
    // loopback/Host/Origin/Sec-Fetch-Site guard before reaching `proxy_dispatch`.
    // Strip browser `Origin` and `Sec-Fetch-Site` headers prior to forwarding so
    // the `:9006` strict-loopback worker does not see `:9000` browser origin headers.
    if kind == ModelKind::Restore {
        if req.extensions().get::<VerifiedLoopbackRestore>().is_none() {
            return rumlx_server::LoopbackRejection::LocalOnly.into_response();
        }
        strip_restore_origin_headers(req.headers_mut());
    }

    let (worker_base, _port) = match sup.running_worker_endpoint(kind) {
        Ok(ep) => ep,
        Err(err) => return error_response(err),
    };

    let normalized_tail = tail.trim_start_matches('/');
    let mut target_url = if normalized_tail.is_empty() {
        format!("{worker_base}/")
    } else {
        format!("{worker_base}/{normalized_tail}")
    };
    if let Some(query) = req.uri().query()
        && !query.is_empty()
    {
        target_url.push('?');
        target_url.push_str(query);
    }

    // Special Review Focus #4 contract:
    // For `POST /proxy/tts/v1/audio/speech` with `ref_audio` and empty/missing `ref_text`,
    // automatically call running ASR `/v1/audio/transcriptions` to fill `ref_text` before forwarding,
    // or return a clear 400 Bad Request when ASR is not running.
    if kind == ModelKind::Tts
        && *req.method() == Method::POST
        && normalized_tail.trim_end_matches('/') == "v1/audio/speech"
    {
        return handle_tts_speech_proxy(sup, &target_url, req).await;
    }

    forward_streaming(sup.http_client(), &target_url, req, sup.subscribe_shutdown()).await
}

async fn handle_tts_speech_proxy(
    sup: Arc<Supervisor>,
    target_url: &str,
    req: Request,
) -> Response {
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();

    if content_type.starts_with("multipart/form-data") {
        handle_tts_multipart_proxy(sup, target_url, req).await
    } else if content_type.starts_with("application/json") || content_type.is_empty() {
        handle_tts_json_proxy(sup, target_url, req).await
    } else {
        forward_streaming(sup.http_client(), target_url, req, sup.subscribe_shutdown()).await
    }
}

async fn handle_tts_json_proxy(
    sup: Arc<Supervisor>,
    target_url: &str,
    req: Request,
) -> Response {
    let (parts, body) = req.into_parts();
    let raw_bytes = match axum::body::to_bytes(body, MAX_BODY_LIMIT_BYTES).await {
        Ok(b) => b,
        Err(err) => {
            return error_response(CtlError::InvalidRequest(format!(
                "failed to read TTS JSON request body: {err}"
            )));
        }
    };

    let mut payload: Value = match serde_json::from_slice(&raw_bytes) {
        Ok(v) => v,
        Err(_) => {
            // Forward malformed JSON as-is so worker produces its standard validation response.
            let rebuilt = Request::from_parts(parts, Body::from(raw_bytes));
            return forward_streaming(sup.http_client(), target_url, rebuilt, sup.subscribe_shutdown()).await;
        }
    };

    let mut auto_filled_ref_text: Option<String> = None;

    if let Some(obj) = payload.as_object_mut() {
        let ref_audio_val = obj
            .get("ref_audio")
            .or_else(|| obj.get("ref_audio_b64"))
            .or_else(|| obj.get("reference_audio"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let ref_text_present = obj
            .get("ref_text")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());

        if let Some(ref_audio_str) = ref_audio_val
            && !ref_text_present
        {
            let audio_bytes = match decode_base64_audio(&ref_audio_str) {
                Ok(b) if !b.is_empty() => b,
                Ok(_) => {
                    return missing_ref_text_bad_request(
                        "ref_audio is empty; provide valid reference audio and ref_text",
                    );
                }
                Err(msg) => return error_response(CtlError::InvalidRequest(msg)),
            };

            let asr_base = match sup.running_worker_endpoint(ModelKind::Asr) {
                Ok((base, _)) => base,
                Err(_) => {
                    return missing_ref_text_bad_request(
                        "voice cloning with ref_audio requires non-empty ref_text, or start the ASR worker (:9004) to auto-transcribe ref_audio (语音克隆需填写参考文本 ref_text，或先启动 ASR 模型自动转写)",
                    );
                }
            };

            let mut shutdown_rx = sup.subscribe_shutdown();
            let transcribed = match transcribe_via_asr(
                sup.http_client(),
                &asr_base,
                audio_bytes,
                "ref_audio.wav",
                "audio/wav",
                &mut shutdown_rx,
            )
            .await
            {
                Ok(text) => text,
                Err(resp) => return resp,
            };

            obj.insert("ref_text".to_string(), Value::String(transcribed.clone()));
            auto_filled_ref_text = Some(transcribed);
        }
    }

    let serialized = match serde_json::to_vec(&payload) {
        Ok(b) => b,
        Err(err) => {
            return error_response(CtlError::Upstream(format!(
                "failed to serialize updated TTS JSON payload: {err}"
            )));
        }
    };

    let req_builder = sup
        .http_client()
        .post(target_url)
        .header(header::CONTENT_TYPE, "application/json")
        .copy_safe_headers(&parts.headers, true);

    let mut shutdown_rx = sup.subscribe_shutdown();
    let upstream = match send_with_shutdown(req_builder.body(serialized), &mut shutdown_rx).await {
        Ok(resp) => resp,
        Err(err) => return error_response(err),
    };

    upstream_to_axum_response(upstream, auto_filled_ref_text.as_deref(), shutdown_rx)
}

struct BufferedMultipartField {
    name: String,
    file_name: Option<String>,
    content_type: Option<String>,
    bytes: Bytes,
}

async fn handle_tts_multipart_proxy(
    sup: Arc<Supervisor>,
    target_url: &str,
    req: Request,
) -> Response {
    let orig_headers = req.headers().clone();
    let mut multipart = match Multipart::from_request(req, &()).await {
        Ok(m) => m,
        Err(err) => {
            return error_response(CtlError::InvalidRequest(format!(
                "invalid multipart/form-data payload: {err}"
            )));
        }
    };

    let mut fields: Vec<BufferedMultipartField> = Vec::new();
    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        let file_name = field.file_name().map(str::to_string);
        let content_type = field.content_type().map(str::to_string);
        let bytes = match field.bytes().await {
            Ok(b) => b,
            Err(err) => {
                return error_response(CtlError::InvalidRequest(format!(
                    "failed reading multipart field `{name}`: {err}"
                )));
            }
        };
        fields.push(BufferedMultipartField {
            name,
            file_name,
            content_type,
            bytes,
        });
    }

    let ref_audio_idx = fields.iter().position(|f| {
        matches!(
            f.name.as_str(),
            "ref_audio" | "reference_audio" | "ref_audio_b64"
        ) && !f.bytes.is_empty()
    });
    let ref_text_non_empty = fields.iter().any(|f| {
        f.name == "ref_text"
            && std::str::from_utf8(&f.bytes).is_ok_and(|s| !s.trim().is_empty())
    });

    let mut auto_filled_ref_text: Option<String> = None;

    if let Some(audio_idx) = ref_audio_idx
        && !ref_text_non_empty
    {
        let asr_base = match sup.running_worker_endpoint(ModelKind::Asr) {
            Ok((base, _)) => base,
            Err(_) => {
                return missing_ref_text_bad_request(
                    "voice cloning with ref_audio requires non-empty ref_text, or start the ASR worker (:9004) to auto-transcribe ref_audio (语音克隆需填写参考文本 ref_text，或先启动 ASR 模型自动转写)",
                );
            }
        };

        let audio_field = &fields[audio_idx];
        let audio_bytes = if audio_field.file_name.is_none()
            && audio_field.name == "ref_audio_b64"
            && let Ok(s) = std::str::from_utf8(&audio_field.bytes)
        {
            match decode_base64_audio(s) {
                Ok(b) => b,
                Err(msg) => return error_response(CtlError::InvalidRequest(msg)),
            }
        } else {
            audio_field.bytes.to_vec()
        };

        let file_name = audio_field
            .file_name
            .as_deref()
            .unwrap_or("ref_audio.wav");
        let mime = audio_field
            .content_type
            .as_deref()
            .unwrap_or("audio/wav");

        let mut shutdown_rx = sup.subscribe_shutdown();
        let transcribed = match transcribe_via_asr(
            sup.http_client(),
            &asr_base,
            audio_bytes,
            file_name,
            mime,
            &mut shutdown_rx,
        )
        .await
        {
            Ok(text) => text,
            Err(resp) => return resp,
        };

        // Remove any empty `ref_text` field and insert the transcribed value.
        fields.retain(|f| f.name != "ref_text");
        fields.push(BufferedMultipartField {
            name: "ref_text".to_string(),
            file_name: None,
            content_type: None,
            bytes: Bytes::from(transcribed.clone()),
        });
        auto_filled_ref_text = Some(transcribed);
    }

    let mut form = reqwest::multipart::Form::new();
    for field in fields {
        let fname = field.file_name.or_else(|| {
            if field.name == "ref_audio" || field.name == "reference_audio" {
                Some("ref_audio.wav".to_string())
            } else {
                None
            }
        });
        let part = build_multipart_part(field.bytes, fname.as_deref(), field.content_type.as_deref());
        form = form.part(field.name, part);
    }

    let req_builder = sup
        .http_client()
        .post(target_url)
        .multipart(form)
        .copy_safe_headers(&orig_headers, true);

    let mut shutdown_rx = sup.subscribe_shutdown();
    let upstream = match send_with_shutdown(req_builder, &mut shutdown_rx).await {
        Ok(resp) => resp,
        Err(err) => return error_response(err),
    };

    upstream_to_axum_response(upstream, auto_filled_ref_text.as_deref(), shutdown_rx)
}

async fn transcribe_via_asr(
    client: &reqwest::Client,
    asr_base: &str,
    audio_bytes: Vec<u8>,
    file_name: &str,
    mime: &str,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<String, Response> {
    let asr_url = format!("{asr_base}/v1/audio/transcriptions");
    let file_part = build_multipart_part(Bytes::from(audio_bytes), Some(file_name), Some(mime));

    let form = reqwest::multipart::Form::new()
        .part("file", file_part)
        .text("language", "auto")
        .text("transcript_mode", "clean");

    let resp = send_with_shutdown(client.post(&asr_url).multipart(form), shutdown_rx)
        .await
        .map_err(|e| {
            error_response(CtlError::Upstream(format!(
                "failed to invoke ASR worker at {asr_url} to auto-fill ref_text: {e}"
            )))
        })?;

    let status = resp.status();
    let body_text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(error_response(CtlError::Upstream(format!(
            "ASR worker returned HTTP {status} while auto-transcribing ref_audio: {body_text}"
        ))));
    }

    let transcribed = serde_json::from_str::<Value>(&body_text)
        .ok()
        .and_then(|v| v.get("text").and_then(Value::as_str).map(str::to_string))
        .unwrap_or(body_text);

    let trimmed = transcribed.trim().to_string();
    if trimmed.is_empty() {
        return Err(missing_ref_text_bad_request(
            "ASR worker returned empty transcript for ref_audio; please provide ref_text manually",
        ));
    }

    Ok(trimmed)
}

fn build_multipart_part(
    bytes: Bytes,
    file_name: Option<&str>,
    content_type: Option<&str>,
) -> reqwest::multipart::Part {
    let make_base = |b: &Bytes| {
        let p = reqwest::multipart::Part::bytes(b.to_vec());
        match file_name {
            Some(fname) => p.file_name(fname.to_string()),
            None => p,
        }
    };
    let part = make_base(&bytes);
    match content_type {
        Some(ct) => part.mime_str(ct).unwrap_or_else(|_| make_base(&bytes)),
        None => part,
    }
}

fn decode_base64_audio(input: &str) -> Result<Vec<u8>, String> {
    let trimmed = input.trim();
    let b64 = if let Some((_, rest)) = trimmed.split_once(";base64,") {
        rest.trim()
    } else {
        trimmed
    };
    let compact: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    BASE64_STD
        .decode(&compact)
        .or_else(|_| BASE64_URL.decode(&compact))
        .map_err(|e| format!("invalid base64 ref_audio payload: {e}"))
}

fn missing_ref_text_bad_request(message: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        axum::Json(json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": "missing_ref_text"
            }
        })),
    )
        .into_response()
}

async fn forward_streaming(
    client: &reqwest::Client,
    target_url: &str,
    req: Request,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Response {
    let (parts, body) = req.into_parts();
    let method = match reqwest::Method::from_bytes(parts.method.as_str().as_bytes()) {
        Ok(m) => m,
        Err(err) => {
            return error_response(CtlError::InvalidRequest(format!(
                "unsupported HTTP method: {err}"
            )));
        }
    };

    let mut req_builder = client
        .request(method, target_url)
        .copy_safe_headers(&parts.headers, false);

    if !matches!(parts.method, Method::GET | Method::HEAD) {
        req_builder = req_builder.body(reqwest::Body::wrap_stream(body.into_data_stream()));
    }

    let upstream = match send_with_shutdown(req_builder, &mut shutdown_rx).await {
        Ok(resp) => resp,
        Err(err) => {
            return error_response(CtlError::Upstream(format!(
                "worker proxy request to {target_url} failed: {err}"
            )));
        }
    };

    upstream_to_axum_response(upstream, None, shutdown_rx)
}

async fn send_with_shutdown(
    req_builder: reqwest::RequestBuilder,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> Result<reqwest::Response, CtlError> {
    if *shutdown_rx.borrow_and_update() {
        return Err(CtlError::Upstream(
            "control plane is shutting down".to_string(),
        ));
    }

    let send_fut = req_builder.send();
    tokio::pin!(send_fut);

    loop {
        tokio::select! {
            biased;
            res = shutdown_rx.changed() => {
                match res {
                    Ok(()) if *shutdown_rx.borrow() => {
                        return Err(CtlError::Upstream(
                            "control plane is shutting down".to_string(),
                        ));
                    }
                    Err(_) if *shutdown_rx.borrow() => {
                        return Err(CtlError::Upstream(
                            "control plane is shutting down".to_string(),
                        ));
                    }
                    Ok(()) => continue,
                    Err(_) => {
                        return send_fut
                            .await
                            .map_err(|e| CtlError::Upstream(e.to_string()));
                    }
                }
            }
            resp = &mut send_fut => {
                return resp.map_err(|e| CtlError::Upstream(e.to_string()));
            }
        }
    }
}

fn upstream_to_axum_response(
    upstream: reqwest::Response,
    auto_ref_text: Option<&str>,
    shutdown_rx: watch::Receiver<bool>,
) -> Response {
    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);

    let mut resp_headers = HeaderMap::new();
    for (name, value) in upstream.headers() {
        if is_hop_by_hop_header(name.as_str()) {
            continue;
        }
        if let (Ok(axum_name), Ok(axum_val)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            resp_headers.append(axum_name, axum_val);
        }
    }

    if let Some(ref_text) = auto_ref_text {
        let encoded = percent_encode_header(ref_text);
        if let Ok(val) = HeaderValue::from_str(&encoded) {
            resp_headers.insert(HeaderName::from_static("x-rumlx-auto-ref-text"), val);
        }
    }

    let stream = cancelable_upstream_stream(upstream, shutdown_rx);
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    *response.headers_mut() = resp_headers;
    response
}

fn cancelable_upstream_stream(
    upstream: reqwest::Response,
    shutdown_rx: watch::Receiver<bool>,
) -> impl Stream<Item = Result<Bytes, reqwest::Error>> {
    let inner = Box::pin(upstream.bytes_stream());
    futures_util::stream::unfold(
        (inner, Some(shutdown_rx)),
        |(mut inner, mut shutdown_rx)| async move {
            loop {
                let Some(rx) = shutdown_rx.as_mut() else {
                    let item = inner.next().await?;
                    return Some((item, (inner, None)));
                };

                if *rx.borrow_and_update() {
                    return None;
                }

                enum Step {
                    Shutdown,
                    SenderClosed,
                    ChangedFalse,
                    Chunk(Option<Result<Bytes, reqwest::Error>>),
                }

                let step = tokio::select! {
                    biased;
                    res = rx.changed() => {
                        match res {
                            Ok(()) => {
                                if *rx.borrow() {
                                    Step::Shutdown
                                } else {
                                    Step::ChangedFalse
                                }
                            }
                            Err(_) => {
                                if *rx.borrow() {
                                    Step::Shutdown
                                } else {
                                    Step::SenderClosed
                                }
                            }
                        }
                    }
                    item = inner.next() => Step::Chunk(item),
                };

                match step {
                    Step::Shutdown => return None,
                    Step::ChangedFalse => continue,
                    Step::SenderClosed => {
                        shutdown_rx = None;
                        continue;
                    }
                    Step::Chunk(Some(item)) => return Some((item, (inner, shutdown_rx))),
                    Step::Chunk(None) => return None,
                }
            }
        },
    )
}

// Helper taking ownership of `reqwest::RequestBuilder` cleanly.
trait HeaderCopyExt {
    fn copy_safe_headers(self, headers: &HeaderMap, strip_body_headers: bool) -> Self;
}

impl HeaderCopyExt for reqwest::RequestBuilder {
    fn copy_safe_headers(mut self, headers: &HeaderMap, strip_body_headers: bool) -> Self {
        for (name, value) in headers {
            let lower = name.as_str().to_ascii_lowercase();
            if is_hop_by_hop_header(&lower) || lower == "host" {
                continue;
            }
            if strip_body_headers
                && matches!(lower.as_str(), "content-type" | "content-length")
            {
                continue;
            }
            if let Ok(val_bytes) = reqwest::header::HeaderValue::from_bytes(value.as_bytes())
                && let Ok(req_name) = reqwest::header::HeaderName::from_bytes(name.as_str().as_bytes())
            {
                self = self.header(req_name, val_bytes);
            }
        }
        self
    }
}

fn is_hop_by_hop_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
    )
}

fn strip_restore_origin_headers(headers: &mut HeaderMap) {
    headers.remove(header::ORIGIN);
    headers.remove(HeaderName::from_static("sec-fetch-site"));
}

fn percent_encode_header(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b' ') {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supervisor::SupervisorConfig;

    #[test]
    fn test_strip_restore_origin_headers_removes_origin_and_sec_fetch_site() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:9000"),
        );
        headers.insert(
            HeaderName::from_static("sec-fetch-site"),
            HeaderValue::from_static("same-origin"),
        );
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );

        strip_restore_origin_headers(&mut headers);

        assert!(headers.get(header::ORIGIN).is_none());
        assert!(headers.get("sec-fetch-site").is_none());
        assert_eq!(
            headers
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
    }

    #[tokio::test]
    async fn test_proxy_dispatch_restore_fails_closed_without_verified_extension() {
        let models_tmp = tempfile::tempdir().expect("models tmp");
        let data_tmp = tempfile::tempdir().expect("data tmp");
        let cfg = SupervisorConfig {
            worker_bin: std::path::PathBuf::from("/usr/bin/false"),
            host: "127.0.0.1".to_string(),
            serve_port: 9000,
            models_dirs: vec![models_tmp.path().to_path_buf()],
            data_dir: data_tmp.path().to_path_buf(),
            mock_workers: true,
            factories: Vec::new(),
        };
        let sup = Supervisor::new(cfg).expect("supervisor");

        // Directly calling `proxy_dispatch` without `VerifiedLoopbackRestore` MUST fail closed 403.
        let req = Request::builder()
            .method(Method::POST)
            .uri("/proxy/restore/v1/restore/jobs")
            .body(Body::empty())
            .unwrap();
        let resp = proxy_dispatch(sup, "restore", "v1/restore/jobs", req).await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }
}
