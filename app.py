import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from pipeline.metrics import SURFACE_LABELS_TR, format_homography, surface_metrics
from pipeline.perspective import (
    CORNER_NAMES,
    check_placement,
    floor_span_at_depth,
    prepare_furniture,
    real_size_ratio,
    stage_furniture,
    suggest_placement_quad,
)
from pipeline.preprocessing import DENOISE_METHODS, preprocess_room
from pipeline.segmentation import SURFACE_CLASSES, SurfaceSegmenter
from utils.visualization import (
    SURFACE_COLORS,
    checkerboard_preview,
    draw_placement_grid,
    darkest_region,
    luminance_chart,
    luminance_statistics,
    mask_to_rgb,
    overlay_masks,
)

PROJECT_ROOT = Path(__file__).resolve().parent
ROOMS_DIR = PROJECT_ROOT / "assets" / "rooms"
FURNITURE_DIR = PROJECT_ROOT / "assets" / "furniture"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
THUMBNAIL_SIZE = (320, 220)
DEFAULT_FURNITURE_WIDTH_CM = {
    "kanepe_bej.jpg": 260,
    "kanepe_kahve.jpg": 300,
    "koltuk.jpg": 100,
    "kanepe.png": 200,
    "sifonyer.png": 90,
}
DEFAULT_ROOM_WIDTH_CM = 450
OFFSET_KEYS = [f"offset_{index}_{axis}" for index in range(4) for axis in ("x", "y")]

st.set_page_config(page_title="Sanal Eşya Yerleştirme", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1300px;}
    .step-title {font-size: 1.15rem; font-weight: 600; margin: 1.2rem 0 0.4rem 0;}
    .step-number {display: inline-block; width: 1.7rem; height: 1.7rem; line-height: 1.7rem; text-align: center;
        border-radius: 50%; background: #2e7d5b; color: white; margin-right: 0.5rem; font-size: 0.95rem;}
    .subtle {color: #6b7280; font-size: 0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def list_assets(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def decode_image(data: bytes, mode: str) -> np.ndarray:
    return np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert(mode))


def encode_png(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def fit_on_canvas(image: np.ndarray, size: tuple[int, int], background: int = 245) -> np.ndarray:
    width, height = size
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), background, dtype=np.uint8)
    top = (height - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def crop_to_fill(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    scale = max(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (int(np.ceil(image.shape[1] * scale)), int(np.ceil(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    top = (resized.shape[0] - height) // 2
    left = (resized.shape[1] - width) // 2
    return resized[top:top + height, left:left + width]


@st.cache_data(show_spinner=False)
def room_thumbnail(path: str) -> np.ndarray:
    return crop_to_fill(decode_image(Path(path).read_bytes(), "RGB"), THUMBNAIL_SIZE)


@st.cache_data(show_spinner=False)
def prepared_furniture(data: bytes) -> tuple[np.ndarray, bool]:
    return prepare_furniture(decode_image(data, "RGBA"))


@st.cache_data(show_spinner=False)
def furniture_thumbnail(path: str) -> np.ndarray:
    furniture, _ = prepared_furniture(Path(path).read_bytes())
    alpha = furniture[:, :, 3:4].astype(np.float32) / 255.0
    flattened = (furniture[:, :, :3] * alpha + 245 * (1 - alpha)).astype(np.uint8)
    return fit_on_canvas(flattened, THUMBNAIL_SIZE)


@st.cache_resource(show_spinner="Bölütlendirme modeli hazırlanıyor...")
def load_segmenter(use_model: bool) -> SurfaceSegmenter:
    return SurfaceSegmenter(use_model=use_model)


@st.cache_data(show_spinner="Oda analiz ediliyor...")
def analyze_room(room_bytes: bytes, long_side: int, clip_limit: float, denoise_method: str, use_model: bool):
    result = preprocess_room(decode_image(room_bytes, "RGB"), long_side, clip_limit, denoise_method)
    segmentation = load_segmenter(use_model).segment(result.enhanced)
    return result.resized, result.enhanced, result.scale, segmentation.masks, segmentation.backend, segmentation.notes


def reset_offsets() -> None:
    for key in OFFSET_KEYS:
        st.session_state[key] = 0


def default_furniture_width(path: Path | None) -> int:
    if path is None:
        return 200
    return DEFAULT_FURNITURE_WIDTH_CM.get(path.name, 200)


def select(kind: str, path: Path) -> None:
    st.session_state[kind] = path
    if kind == "furniture":
        st.session_state["furniture_width_cm"] = default_furniture_width(path)
    reset_offsets()


def furniture_uploaded() -> None:
    st.session_state["furniture_width_cm"] = 200
    reset_offsets()


def step_title(number: int, text: str) -> None:
    st.markdown(f"<div class='step-title'><span class='step-number'>{number}</span>{text}</div>", unsafe_allow_html=True)


def gallery(kind: str, paths: list[Path], thumbnail_function, columns_per_row: int = 5) -> None:
    for start in range(0, len(paths), columns_per_row):
        columns = st.columns(columns_per_row)
        for column, path in zip(columns, paths[start:start + columns_per_row]):
            with column:
                selected = st.session_state.get(kind) == path
                with st.container(border=True):
                    st.image(thumbnail_function(str(path)), width="stretch")
                    st.button(
                        "✓ Seçili" if selected else "Seç",
                        key=f"{kind}_{path.name}",
                        type="primary" if selected else "secondary",
                        width="stretch",
                        on_click=select,
                        args=(kind, path),
                    )


room_paths = list_assets(ROOMS_DIR)
furniture_paths = list_assets(FURNITURE_DIR)
real_rooms = [path for path in room_paths if not path.name.startswith("bos_oda")]
st.session_state.setdefault("room", (real_rooms or room_paths or [None])[0])
st.session_state.setdefault("furniture", next((path for path in furniture_paths if path.suffix.lower() == ".jpg"), furniture_paths[0] if furniture_paths else None))
for key in OFFSET_KEYS:
    st.session_state.setdefault(key, 0)
st.session_state.setdefault("furniture_width_cm", default_furniture_width(st.session_state["furniture"]))
st.session_state.setdefault("room_width_cm", DEFAULT_ROOM_WIDTH_CM)

with st.sidebar:
    st.header("Gelişmiş ayarlar")
    st.caption("Sunumda görüntü işleme parametrelerinin etkisini göstermek için.")
    use_model = st.radio("Bölütlendirme yöntemi", ["SegFormer (derin öğrenme)", "Klasik OpenCV"]) == "SegFormer (derin öğrenme)"
    long_side = st.select_slider("Çalışma çözünürlüğü", options=[640, 768, 960, 1280], value=960)
    clip_limit = st.slider("CLAHE clip limit", 1.0, 4.0, 2.0, 0.1)
    denoise_method = st.radio("Gürültü azaltma", DENOISE_METHODS, format_func=lambda name: "Bilateral" if name == "bilateral" else "Gaussian")
    perspective_tilt = st.slider("Perspektif daralması", 0.0, 0.3, 0.06, 0.01)
    overlap_threshold = st.slider("Kapı/pencere kesişim eşiği", 0.0, 0.5, 0.05, 0.01)
    shadow_opacity = st.slider("Gölge koyuluğu", 0.0, 0.9, 0.45, 0.05)
    lighting_strength = st.slider("Işık uyumu", 0.0, 1.0, 0.5, 0.05)

st.title("Sanal Eşya Yerleştirme")
st.markdown("<div class='subtle'>Boş bir oda fotoğrafı seçin, bir mobilya seçin; sistem zemini bulup mobilyayı perspektife uygun şekilde yerleştirsin.</div>", unsafe_allow_html=True)

step_title(1, "Oda seçin")
gallery("room", room_paths, room_thumbnail)
with st.expander("Kendi oda fotoğrafını yükle"):
    room_upload = st.file_uploader("Oda fotoğrafı", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed", on_change=reset_offsets)

step_title(2, "Mobilya seçin")
gallery("furniture", furniture_paths, furniture_thumbnail)
with st.expander("Kendi mobilya görselini yükle (şeffaf PNG veya düz arka planlı JPG)"):
    furniture_upload = st.file_uploader("Mobilya görseli", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed", on_change=furniture_uploaded)

room_bytes = room_upload.getvalue() if room_upload else (st.session_state["room"].read_bytes() if st.session_state["room"] else None)
furniture_bytes = furniture_upload.getvalue() if furniture_upload else (st.session_state["furniture"].read_bytes() if st.session_state["furniture"] else None)
if room_bytes is None or furniture_bytes is None:
    st.info("Devam etmek için bir oda ve bir mobilya seçin.")
    st.stop()

resized, enhanced, scale, masks, backend, notes = analyze_room(room_bytes, long_side, clip_limit, denoise_method, use_model)
furniture, background_removed = prepared_furniture(furniture_bytes)
image_height, image_width = resized.shape[:2]

step_title(3, "Sonuç")
result_column, control_column = st.columns([3, 1.15], gap="large")

with control_column:
    st.markdown("**Yerleşimi ayarla**")
    use_real_size = st.toggle("Gerçek ölçü kullan", value=True, help="Boyut, mobilya genişliğinin oda genişliğine oranından hesaplanır")
    if use_real_size:
        room_column, furniture_column = st.columns(2)
        room_width_cm = room_column.number_input("Oda genişliği (cm)", 150, 1500, step=10, key="room_width_cm")
        furniture_width_cm = furniture_column.number_input("Mobilya genişliği (cm)", 30, 600, step=5, key="furniture_width_cm")
        size_ratio = real_size_ratio(furniture_width_cm, room_width_cm)
        st.caption(f"Ölçek oranı: {furniture_width_cm} / {room_width_cm} = {size_ratio:.2f}")
    else:
        size_ratio = st.slider("Boyut", 0.2, 0.9, 0.6, 0.05, help="Mobilya genişliğinin o noktadaki zemin genişliğine oranı")
    horizontal_shift = st.slider("Sola / sağa", -40, 40, 0, 1, format="%d%%")
    depth_ratio = st.slider("İleri / geri", 0.05, 0.95, 0.3, 0.05, help="Küçük değer: duvara yakın, büyük değer: kameraya yakın")
    floor_span = floor_span_at_depth(masks["floor"], depth_ratio)
    if use_real_size and furniture_width_cm > 0.95 * room_width_cm:
        st.warning("Mobilya oda genişliğinden büyük; oran %95 ile sınırlandı.")
    if use_real_size and not floor_span.walls_visible:
        st.caption("⚠️ Bu derinlikte yan duvar fotoğrafa girmiyor; oda genişliği kadrajdaki zeminden ölçülüyor, mobilya olduğundan büyük görünebilir.")
    base_quad = suggest_placement_quad(masks["floor"], furniture.shape[0] / furniture.shape[1], size_ratio, depth_ratio, perspective_tilt)
    base_quad[:, 0] += horizontal_shift / 100.0 * image_width
    with st.expander("İnce ayar: köşeleri tek tek kaydır"):
        st.caption(
            "Mobilya, fotoğrafta 4 köşesi olan bir alana yerleştirilir (P1 sol-üst, P2 sağ-üst, P3 sağ-alt, P4 sol-alt). "
            "Buradaki değerler her köşeyi otomatik önerilen konumdan kaç piksel kaydıracağını belirler. "
            "Örneğin sağ köşeleri (P2, P3) biraz yukarı almak mobilyayı hafifçe yana döndürür; x sağa, y aşağı doğru artar."
        )
        for index, name in enumerate(CORNER_NAMES):
            st.markdown(f"<span class='subtle'>P{index + 1} · {name}</span>", unsafe_allow_html=True)
            x_column, y_column = st.columns(2)
            x_column.number_input("x", -300, 300, step=5, key=f"offset_{index}_x")
            y_column.number_input("y", -300, 300, step=5, key=f"offset_{index}_y")
        st.button("Sıfırla", on_click=reset_offsets, width="stretch")
    offsets = np.array([[st.session_state[f"offset_{index}_x"], st.session_state[f"offset_{index}_y"]] for index in range(4)], dtype=np.float32)
    destination_points = base_quad + offsets
    placement = check_placement(destination_points, masks, overlap_threshold)
    if placement.is_valid:
        st.success("**Yerleşim uygun**  \nMobilya zemine oturuyor; kapıyı ve pencereyi kapatmıyor.", icon="✅")
    for warning in placement.warnings:
        title, _, detail = warning.partition(": ")
        st.warning(f"**{title}**  \n{detail}", icon="⚠️")

staging = stage_furniture(resized, furniture, destination_points, masks["floor"], shadow_opacity, lighting_strength)

with result_column:
    st.image(staging.composite, width="stretch")

with control_column:
    st.download_button("Sonucu indir (PNG)", data=encode_png(staging.composite), file_name="sanal_yerlestirme_sonucu.png", mime="image/png", type="primary", width="stretch")
    method_name = "SegFormer" if backend == "segformer" else "Klasik OpenCV"
    st.caption(f"Bölütlendirme: {method_name} · {image_width}×{image_height} px")

for note in notes:
    st.caption(f"ℹ️ {note}")
if background_removed:
    st.caption("ℹ️ Mobilyanın arka planı k-means + GrabCut ile otomatik kaldırıldı.")

step_title(4, "Görüntü işleme adımları")
st.markdown("<div class='subtle'>Sonucun arkasındaki her aşamanın ara çıktıları.</div>", unsafe_allow_html=True)
tab_preprocess, tab_segment, tab_grid, tab_details = st.tabs(
    ["Ön işleme", "Yüzey bölütlendirme", "Perspektif ızgarası", "Homografi ve birleştirme"]
)

with tab_preprocess:
    left, right = st.columns(2)
    left.image(resized, caption="Orijinal (ölçeklenmiş)", width="stretch")
    right.image(enhanced, caption=f"LAB-L kanalında CLAHE + {denoise_method} filtre", width="stretch")
    before_stats = luminance_statistics(resized)
    after_stats = luminance_statistics(enhanced)
    st.markdown("**CLAHE'nin etkisi**")
    contrast_change = (after_stats["contrast"] / max(before_stats["contrast"], 1e-6) - 1.0) * 100.0
    summary_cards = [
        ("Kontrast (parlaklığın standart sapması)", f"{before_stats['contrast']:.1f}", f"{after_stats['contrast']:.1f}", f"%{contrast_change:+.0f} değişim"),
        (
            "Kullanılan parlaklık aralığı (%2–%98)",
            f"{before_stats['range_low']:.0f}–{before_stats['range_high']:.0f}",
            f"{after_stats['range_low']:.0f}–{after_stats['range_high']:.0f}",
            f"{before_stats['range_high'] - before_stats['range_low']:.0f} → {after_stats['range_high'] - after_stats['range_low']:.0f} ton genişliğinde",
        ),
        ("Çok karanlık pikseller (L < 50)", f"%{before_stats['dark_ratio']:.1f}", f"%{after_stats['dark_ratio']:.1f}", ""),
    ]
    for column, (label, before_value, after_value, note) in zip(st.columns(3), summary_cards):
        column.markdown(
            f"<div style='border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px'>"
            f"<div class='subtle'>{label}</div>"
            f"<div style='font-size:1.45rem;margin-top:4px'><span style='color:#9ca3af'>{before_value}</span>"
            f" <span style='color:#9ca3af'>→</span> <b style='color:#2e7d5b'>{after_value}</b></div>"
            f"<div class='subtle' style='min-height:1.2em'>{note}</div></div>",
            unsafe_allow_html=True,
        )
    chart_column, zoom_column = st.columns([3, 2], gap="large")
    with chart_column:
        st.markdown("**Parlaklık dağılımı**")
        st.altair_chart(luminance_chart(resized, enhanced), width="stretch")
        st.caption("Gri: CLAHE öncesi, yeşil: sonrası. Dağılım ne kadar geniş bir aralığa yayılırsa koyu ve açık tonlar arasındaki ayrım o kadar artar.")
    with zoom_column:
        st.markdown("**En karanlık bölge, yakın plan**")
        dark_before, dark_after = darkest_region(resized, enhanced)
        zoom_left, zoom_right = st.columns(2)
        zoom_left.image(dark_before, caption="Önce", width="stretch")
        zoom_right.image(dark_after, caption="Sonra", width="stretch")
        st.caption(f"Ölçek katsayısı: {scale:.3f}. CLAHE, karanlık bölgelerdeki ayrıntıyı renkleri bozmadan görünür hale getirir.")

with tab_segment:
    left, right = st.columns([3, 2])
    left.image(overlay_masks(resized, masks), caption="Renkli maske bindirmesi", width="stretch")
    metrics = surface_metrics(masks)
    with right:
        for name in SURFACE_CLASSES:
            red, green, blue = SURFACE_COLORS[name]
            value = metrics[f"{SURFACE_LABELS_TR[name]} alanı (%)"]
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0'>"
                f"<span style='width:14px;height:14px;border-radius:3px;background:rgb({red},{green},{blue})'></span>"
                f"<span style='flex:1'>{SURFACE_LABELS_TR[name]}</span><b>%{value:.1f}</b></div>",
                unsafe_allow_html=True,
            )
        st.divider()
        st.metric("Pencere açıklık oranı", f"%{metrics['Pencere açıklık oranı (%)']:.1f}")
        st.metric("Sınıflandırılmamış alan", f"%{metrics['Sınıflandırılmamış alan (%)']:.1f}")
    mask_columns = st.columns(len(SURFACE_CLASSES))
    for column, name in zip(mask_columns, SURFACE_CLASSES):
        column.image(mask_to_rgb(masks[name], name), caption=SURFACE_LABELS_TR[name], width="stretch")

with tab_grid:
    left, right = st.columns([3, 2])
    grid_base = overlay_masks(resized, {name: masks[name] for name in ("floor", "window", "door")}, opacity=0.25)
    left.image(draw_placement_grid(grid_base, destination_points, placement.is_valid), caption="Hedef dörtgen (dst_pts) · beyaz bant: taban izi", width="stretch")
    with right:
        st.metric("Taban izinin zeminde kalan oranı", f"%{placement.footprint_on_floor * 100:.1f}")
        st.metric("Kapı kesişimi", f"%{placement.door_overlap * 100:.1f}")
        st.metric("Pencere kesişimi", f"%{placement.window_overlap * 100:.1f}")
        st.dataframe(
            pd.DataFrame(np.round(destination_points, 1), columns=["x", "y"], index=[f"P{i + 1} {CORNER_NAMES[i]}" for i in range(4)]),
            width="stretch",
        )

with tab_details:
    first, second, third = st.columns(3)
    first.image(checkerboard_preview(furniture), caption="Kaynak mobilya (RGBA)", width="stretch")
    second.image(checkerboard_preview(staging.adjusted_furniture), caption="Işık uyumu sonrası", width="stretch")
    third.image((staging.shadow_alpha / max(float(staging.shadow_alpha.max()), 1e-6) * 255).astype(np.uint8), caption="Temas gölgesi maskesi", width="stretch")
    st.markdown("**Homografi matrisi (3×3)**: kaynak köşeleri hedef dörtgene eşler")
    st.code(format_homography(staging.homography), language="text")
