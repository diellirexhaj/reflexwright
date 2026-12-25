//! Draws the icon of the app in all sizes that Windows asks for, into one .ico file.
//!
//! cargo run -p reflexwright-ui --example icon -- crates/app/assets/reflexwright.ico

fn picture(size: u32) -> Vec<u8> {
    let picture = reflexwright_ui::icon(size);
    let mut file = Vec::new();
    let mut e = png::Encoder::new(&mut file, size, size);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().and_then(|mut w| w.write_image_data(&picture.rgba)).expect("the picture");
    file
}

fn main() {
    let path = std::env::args().nth(1).expect("a path for the icon");
    let sizes = [16u32, 24, 32, 48, 64, 128, 256];
    let pictures = sizes.map(picture);
    let mut file = vec![0, 0, 1, 0, sizes.len() as u8, 0];
    let mut offset = file.len() + 16 * sizes.len();
    for (size, p) in sizes.iter().zip(&pictures) {
        // 256 is written as 0.
        file.extend([*size as u8, *size as u8, 0, 0, 1, 0, 32, 0]);
        file.extend((p.len() as u32).to_le_bytes());
        file.extend((offset as u32).to_le_bytes());
        offset += p.len();
    }
    pictures.iter().for_each(|p| file.extend(p));
    std::fs::write(path, file).expect("the icon");
}
