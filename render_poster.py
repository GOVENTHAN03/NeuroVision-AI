import subprocess
import os
from PIL import Image

def render():
    cwd = os.path.abspath(".")
    html_path = os.path.join(cwd, "poster.html")
    png_path = os.path.join(cwd, "NeuroVision_AI_Poster_A3_Landscape.png")
    pdf_path = os.path.join(cwd, "NeuroVision_AI_Poster_A3_Landscape.pdf")
    thumb_path = os.path.join(cwd, "NeuroVision_AI_Poster_Preview.png")

    file_url = "file:///" + html_path.replace("\\", "/")

    chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    if not os.path.exists(chrome_path):
        chrome_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

    print("Using browser:", chrome_path)

    # 1. Render PNG at 4961x3508 (A3 Landscape 300 DPI)
    print("Rendering A3 Landscape PNG (4961x3508)...")
    png_cmd = [
        chrome_path,
        "--headless=new",
        f"--screenshot={png_path}",
        "--window-size=4961,3508",
        "--hide-scrollbars",
        "--disable-gpu",
        "--force-device-scale-factor=1",
        "--virtual-time-budget=5000",
        file_url
    ]

    res_png = subprocess.run(png_cmd, capture_output=True, text=True)
    print("PNG render exit code:", res_png.returncode)
    if res_png.stderr:
        print("PNG stderr:", res_png.stderr.strip()[:300])

    if os.path.exists(png_path):
        im = Image.open(png_path)
        print(f"Verified PNG Dimensions: {im.size[0]} x {im.size[1]} pixels (300 DPI A3 Landscape)")
        print(f"File size: {os.path.getsize(png_path) / (1024*1024):.2f} MB")

        # Generate a high-quality 1920px preview thumbnail
        thumb_width = 1920
        thumb_height = int(3508 * (1920 / 4961))
        thumb = im.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        thumb.save(thumb_path, "PNG", optimize=True)
        print(f"Generated Preview Thumbnail: {thumb_path} ({thumb.size[0]}x{thumb.size[1]})")
    else:
        print("ERROR: PNG file was not generated!")

    # 2. Render PDF (A3 Landscape: 420mm x 297mm = 16.535 x 11.693 inches)
    print("\nRendering A3 Landscape PDF...")
    pdf_cmd = [
        chrome_path,
        "--headless=new",
        f"--print-to-pdf={pdf_path}",
        "--print-to-pdf-no-header",
        "--paper-width=16.5354",
        "--paper-height=11.6929",
        "--hide-scrollbars",
        "--disable-gpu",
        "--virtual-time-budget=5000",
        file_url
    ]

    res_pdf = subprocess.run(pdf_cmd, capture_output=True, text=True)
    print("PDF render exit code:", res_pdf.returncode)
    if os.path.exists(pdf_path):
        print(f"Verified PDF Generated: {pdf_path}")
        print(f"File size: {os.path.getsize(pdf_path) / (1024*1024):.2f} MB")
    else:
        print("ERROR: PDF file was not generated!")

if __name__ == "__main__":
    render()
