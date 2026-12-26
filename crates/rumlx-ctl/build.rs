fn main() {
    println!("cargo:rerun-if-changed=../../web");
    println!("cargo:rerun-if-changed=../../web/index.html");
    println!("cargo:rerun-if-changed=../../web/app.js");
    println!("cargo:rerun-if-changed=../../web/styles.css");
    println!("cargo:rerun-if-changed=../../web/visualizer.js");
}
