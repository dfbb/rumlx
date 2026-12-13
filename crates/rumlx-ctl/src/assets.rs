use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use rust_embed::RustEmbed;

/// Embedded zero-build ES module Web SPA bundled directly from `web/`.
#[derive(RustEmbed)]
#[folder = "../../web/"]
pub struct WebAssets;

/// Serves `GET /` -> `web/index.html`.
pub async fn index_handler() -> Response {
    serve_embedded_path("index.html")
}

/// Serves embedded static assets (`styles.css`, `app.js`, `visualizer.js`, etc.)
/// and falls back to `index.html` for client-side SPA routes (never swallowing `/api` or `/proxy`).
pub async fn static_fallback_handler(uri: axum::http::Uri) -> Response {
    let raw_path = uri.path().trim_start_matches('/');
    if raw_path.is_empty() {
        return serve_embedded_path("index.html");
    }

    // Never mask missing API or proxy routes with HTML.
    if raw_path == "api"
        || raw_path.starts_with("api/")
        || raw_path == "proxy"
        || raw_path.starts_with("proxy/")
    {
        return (
            StatusCode::NOT_FOUND,
            axum::Json(serde_json::json!({
                "error": {
                    "message": format!("route not found: /{}", raw_path),
                    "code": "not_found"
                }
            })),
        )
            .into_response();
    }

    if WebAssets::get(raw_path).is_some() {
        return serve_embedded_path(raw_path);
    }

    // If the request looks like a missing asset with a file extension, return 404.
    if raw_path.rsplit('/').next().is_some_and(|seg| seg.contains('.')) {
        return (StatusCode::NOT_FOUND, "asset not found").into_response();
    }

    serve_embedded_path("index.html")
}

fn serve_embedded_path(path: &str) -> Response {
    let Some(file) = WebAssets::get(path) else {
        return (StatusCode::NOT_FOUND, "embedded web asset not found").into_response();
    };

    let content_type = mime_for_path(path);
    let mut resp = Response::new(axum::body::Body::from(file.data.into_owned()));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, must-revalidate"),
    );
    resp
}

fn mime_for_path(path: &str) -> &'static str {
    let ext = path
        .rsplit('.')
        .next()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}
