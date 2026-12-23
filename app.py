import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
from PIL import Image, ImageOps

from pipeline.metrics import SURFACE_LABELS_TR, format_homography, surface_metrics
from pipeline.perspective import CORNER_NAMES, prepare_furniture
from pipeline.planner import FurnitureItem, base_center, compose_plan, item_at_point, plan_room, position_from_point
from pipeline.room_geometry import (
    DEFAULT_CEILING_HEIGHT_CM,
    STANDARD_DOOR_HEIGHT_CM,
    check_scale_consistency,
    estimate_room_scale,
    scale_from_room_width,
)
from pipeline.preprocessing import DENOISE_METHODS, preprocess_room
from pipeline.segmentation import SURFACE_CLASSES, SurfaceSegmenter
from utils.visualization import (
    SURFACE_COLORS,
    ITEM_COLORS,
    checkerboard_preview,
    darkest_region,
    draw_plan,
    draw_scale_overlay,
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
FURNITURE_INFO = {
    "kanepe_bej.jpg": ("Bej kanepe", 260),
    "kanepe_kahve.jpg": ("Kahverengi kanepe", 300),
    "koltuk.jpg": ("Koltuk", 100),
    "kanepe.png": ("Mavi kanepe", 200),
    "sifonyer.png": ("Şifonyer", 90),
    "koltuk_yesil.jpg": ("Yeşil döner koltuk", 75),
    "koltuk_ahsap_gri.jpg": ("Ahşap berjer", 70),
}
DEFAULT_ROOM_WIDTH_CM = 450

st.set_page_config(page_title="Sanal Eşya Yerleştirme", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1300px;}
    .step-title {font-size: 1.15rem; font-weight: 600; margin: 1.2rem 0 0.4rem 0;}
    .step-number {display: inline-block; width: 1.7rem; height: 1.7rem; line-height: 1.7rem; text-align: center;
        border-radius: 50%; background: #2e7d5b; color: white; margin-right: 0.5rem; font-size: 0.95rem;}
    .subtle {color: #6b7280; font-size: 0.92rem;}
    .report-card {border: 1px solid #e5e7eb; border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; font-size: 0.93rem;}
    .report-title {font-weight: 600; margin-bottom: 4px;}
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


def furniture_info(path: Path) -> tuple[str, int]:
    return FURNITURE_INFO.get(path.name, (path.stem.replace("_", " ").capitalize(), 200))


def add_item(source: str, name: str, width_cm: int) -> None:
    st.session_state["next_item_id"] += 1
    item_id = st.session_state["next_item_id"]
    st.session_state["items"].append({"id": item_id, "source": source, "name": name})
    st.session_state[f"width_{item_id}"] = width_cm


def remove_item(item_id: int) -> None:
    st.session_state["items"] = [item for item in st.session_state["items"] if item["id"] != item_id]


def add_uploaded_furniture() -> None:
    upload = st.session_state.get("furniture_upload")
    if upload is None:
        return
    key = f"upload:{upload.name}:{len(st.session_state['uploads'])}"
    st.session_state["uploads"][key] = upload.getvalue()
    add_item(key, Path(upload.name).stem, 200)


def item_bytes(source: str) -> bytes:
    if source.startswith("upload:"):
        return st.session_state["uploads"][source]
    return Path(source).read_bytes()


def select_room(path: Path) -> None:
    st.session_state["room"] = path
    reset_positions()


def position_state(item_id: int) -> dict:
    return st.session_state["positions"].setdefault(item_id, {"manual": False, "depth": 0.05, "center": 0.5, "offsets": [[0, 0] for _ in range(4)]})


def widget_key(name: str, item_id: int) -> str:
    version = st.session_state["widget_versions"].get(item_id, 0)
    return f"w_{name}_{item_id}_v{version}"


def forget_position_widgets(item_id: int) -> None:
    st.session_state["widget_versions"][item_id] = st.session_state["widget_versions"].get(item_id, 0) + 1


def sync_position(item_id: int, field: str, widget_key: str, corner: int | None = None, axis: int | None = None) -> None:
    state = position_state(item_id)
    if field == "offsets":
        state["offsets"][corner][axis] = st.session_state[widget_key]
    else:
        state[field] = st.session_state[widget_key]


def reset_positions() -> None:
    for item_id in list(st.session_state.get("positions", {})):
        st.session_state["positions"][item_id] = {"manual": False, "depth": 0.05, "center": 0.5, "offsets": [[0, 0] for _ in range(4)]}
        forget_position_widgets(item_id)


def step_title(number: int, text: str) -> None:
    st.markdown(f"<div class='step-title'><span class='step-number'>{number}</span>{text}</div>", unsafe_allow_html=True)


def room_gallery(paths: list[Path], columns_per_row: int = 5) -> None:
    for start in range(0, len(paths), columns_per_row):
        columns = st.columns(columns_per_row)
        for column, path in zip(columns, paths[start:start + columns_per_row]):
            with column:
                selected = st.session_state.get("room") == path
                with st.container(border=True):
                    st.image(room_thumbnail(str(path)), width="stretch")
                    st.button("✓ Seçili" if selected else "Seç", key=f"room_{path.name}", type="primary" if selected else "secondary", width="stretch", on_click=select_room, args=(path,))


def furniture_gallery(paths: list[Path], columns_per_row: int = 5) -> None:
    for start in range(0, len(paths), columns_per_row):
        columns = st.columns(columns_per_row)
        for column, path in zip(columns, paths[start:start + columns_per_row]):
            name, width_cm = furniture_info(path)
            with column:
                with st.container(border=True):
                    st.image(furniture_thumbnail(str(path)), width="stretch")
                    st.caption(f"{name} · varsayılan {width_cm} cm")
                    st.button("+ Ekle", key=f"add_{path.name}", width="stretch", on_click=add_item, args=(str(path), name, width_cm))


def color_dot(index: int) -> str:
    red, green, blue = ITEM_COLORS[index % len(ITEM_COLORS)]
    return f"<span style='display:inline-block;width:12px;height:12px;border-radius:50%;background:rgb({red},{green},{blue});margin-right:6px'></span>"


room_paths = list_assets(ROOMS_DIR)
furniture_paths = list_assets(FURNITURE_DIR)
real_rooms = [path for path in room_paths if not path.name.startswith("bos_oda")]
st.session_state.setdefault("room", (real_rooms or room_paths or [None])[0])
st.session_state.setdefault("uploads", {})
st.session_state.setdefault("next_item_id", 0)
st.session_state.setdefault("positions", {})
st.session_state.setdefault("widget_versions", {})
if "items" not in st.session_state:
    st.session_state["items"] = []
    for file_name in ("kanepe_bej.jpg", "koltuk.jpg"):
        path = FURNITURE_DIR / file_name
        if path.exists():
            add_item(str(path), *furniture_info(path))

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

st.title("Mobilyam bu odaya sığar mı?")
st.markdown(
    "<div class='subtle'>İlandaki boş odanın fotoğrafını seçin ve kendi mobilyalarınızı gerçek ölçüleriyle ekleyin. "
    "Sistem fotoğraftan oda ölçeğini tahmin eder, kapı önünü boş bırakarak her eşya için en uygun yeri bulur "
    "ve sığıp sığmadığını raporlar.</div>",
    unsafe_allow_html=True,
)

step_title(1, "Oda fotoğrafını seçin")
room_gallery(room_paths)
with st.expander("Kendi oda fotoğrafını yükle"):
    room_upload = st.file_uploader("Oda fotoğrafı", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")

step_title(2, "Mobilyalarınızı ekleyin")
furniture_gallery(furniture_paths)
with st.expander("Kendi mobilya görselini ekle (şeffaf PNG veya düz arka planlı JPG)"):
    st.file_uploader("Mobilya görseli", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed", key="furniture_upload", on_change=add_uploaded_furniture)

items_state = st.session_state["items"]
if items_state:
    st.markdown("**Eklenen mobilyalar** · genişliği kendi eşyanızın ölçüsüne göre girin")
    for index, item in enumerate(items_state):
        name_column, width_column, remove_column = st.columns([3, 2, 1], vertical_alignment="bottom")
        name_column.markdown(f"{color_dot(index)}**{index + 1}. {item['name']}**", unsafe_allow_html=True)
        width_column.number_input("Genişlik (cm)", 30, 600, step=5, key=f"width_{item['id']}")
        remove_column.button("Kaldır", key=f"remove_{item['id']}", on_click=remove_item, args=(item["id"],), width="stretch")

room_bytes = room_upload.getvalue() if room_upload else (st.session_state["room"].read_bytes() if st.session_state["room"] else None)
if room_bytes is None:
    st.info("Devam etmek için bir oda fotoğrafı seçin.")
    st.stop()
if not items_state:
    st.info("Devam etmek için en az bir mobilya ekleyin.")
    st.stop()

resized, enhanced, scale_factor, masks, backend, notes = analyze_room(room_bytes, long_side, clip_limit, denoise_method, use_model)
image_height, image_width = resized.shape[:2]
items = []
background_removed_any = False
for item in items_state:
    image, removed = prepared_furniture(item_bytes(item["source"]))
    background_removed_any = background_removed_any or removed
    items.append(FurnitureItem(item["name"], image, float(st.session_state[f"width_{item['id']}"])))

step_title(3, "Oda ölçüsü")
scale_column, info_column = st.columns([1.2, 2], gap="large")
with scale_column:
    scale_source = st.radio(
        "Ölçek kaynağı",
        ["Otomatik (tavan yüksekliğinden)", "Oda genişliğini ben gireyim"],
        help="Otomatik modda arka duvarın tavandan zemine piksel yüksekliği, girilen tavan yüksekliğine bölünerek piksel/cm oranı bulunur.",
    )
    if scale_source.startswith("Otomatik"):
        ceiling_height_cm = st.number_input("Tavan yüksekliği (cm)", 200, 400, int(DEFAULT_CEILING_HEIGHT_CM), 5)
        room_scale = estimate_room_scale(masks, ceiling_height_cm)
        manual_width = None
    else:
        ceiling_height_cm = DEFAULT_CEILING_HEIGHT_CM
        manual_width = st.number_input("Oda genişliği (cm)", 150, 1500, DEFAULT_ROOM_WIDTH_CM, 10)
        room_scale = scale_from_room_width(masks, manual_width)
    if room_scale is None and manual_width is None:
        st.warning("Fotoğrafta tavan ya da kapı bulunamadığı için ölçek otomatik hesaplanamadı. Oda genişliğini elle girin.")
        manual_width = DEFAULT_ROOM_WIDTH_CM
        room_scale = scale_from_room_width(masks, manual_width)
if room_scale is None:
    st.error("Zemin bulunamadığı için ölçüm yapılamadı. Başka bir fotoğraf deneyin.")
    st.stop()
scale_check = check_scale_consistency(masks, room_scale)
with info_column:
    metric_columns = st.columns(3)
    estimated_width = manual_width if manual_width else float(np.median(scale_check.widths_cm))
    metric_columns[0].metric("Oda genişliği" if manual_width else "Tahmini oda genişliği", f"~{estimated_width:.0f} cm")
    metric_columns[1].metric("Ölçek referansı", "Kullanıcı" if manual_width else room_scale.reference.capitalize())
    metric_columns[2].metric("Kamera yüksekliği", f"~{room_scale.camera_height_cm:.0f} cm")
    if room_scale.door_height_px is not None and room_scale.door_row is not None and room_scale.reference != "kapı":
        door_based = room_scale.door_height_px / room_scale.px_per_cm(room_scale.door_row)
        st.caption(f"Çapraz kontrol: kapı bu ölçekle ~{door_based:.0f} cm yüksekliğinde ölçülüyor (standart iç kapı ~{STANDARD_DOOR_HEIGHT_CM:.0f} cm).")
    widths_text = " · ".join(f"{width:.0f} cm" for width in scale_check.widths_cm)
    if scale_check.reliable:
        st.success(f"**Ölçek tutarlı.** Oda genişliği arka, orta ve ön kısımda benzer ölçülüyor: {widths_text}.", icon="✅")
    else:
        st.warning(
            f"**Ölçek güvenilir değil.** Oda genişliği farklı derinliklerde çok farklı ölçülüyor ({widths_text}). "
            "Fotoğraf köşeden çekilmiş ya da yan duvarlar görünmüyor olabilir. 'Oda genişliğini ben gireyim' seçeneğini kullanın.",
            icon="⚠️",
        )

step_title(4, "Sonuç ve sığar mı raporu")
with st.expander("Konumları elle düzenle"):
    st.caption("Sistem her eşyaya otomatik yer bulur. Sonuç görselinde eşyayı sürükleyerek ya da burada ayarlayarak kendiniz konumlandırabilirsiniz.")
    labels = [f"{index + 1}. {item.name}" for index, item in enumerate(items)]
    selected_label = st.selectbox("Eşya", labels)
    selected_index = labels.index(selected_label)
    selected_id = items_state[selected_index]["id"]
    selected_state = position_state(selected_id)
    manual_key = widget_key("manual", selected_id)
    if st.toggle("Bu eşyayı elle konumlandır", value=selected_state["manual"], key=manual_key, on_change=sync_position, args=(selected_id, "manual", manual_key)):
        center_key, depth_key = widget_key("center", selected_id), widget_key("depth", selected_id)
        st.slider("Sola / sağa (duvardan duvara oran)", 0.0, 1.0, float(selected_state["center"]), 0.01, key=center_key, on_change=sync_position, args=(selected_id, "center", center_key))
        st.slider("İleri / geri (0 = arka duvar)", 0.0, 0.95, float(selected_state["depth"]), 0.01, key=depth_key, on_change=sync_position, args=(selected_id, "depth", depth_key))
        st.markdown("<span class='subtle'>İnce ayar: köşeleri piksel olarak kaydır (P1 sol-üst, P2 sağ-üst, P3 sağ-alt, P4 sol-alt)</span>", unsafe_allow_html=True)
        for corner_index in range(4):
            x_column, y_column = st.columns(2)
            for column, axis, axis_name in ((x_column, 0, "x"), (y_column, 1, "y")):
                offset_key = widget_key(f"off{corner_index}{axis_name}", selected_id)
                column.number_input(
                    f"P{corner_index + 1} {axis_name}",
                    -300,
                    300,
                    int(selected_state["offsets"][corner_index][axis]),
                    5,
                    key=offset_key,
                    on_change=sync_position,
                    args=(selected_id, "offsets", offset_key, corner_index, axis),
                )
    st.button("Tüm eşyaları otomatik yerleşime döndür", on_click=reset_positions)

manual_settings = {}
for index, item in enumerate(items_state):
    state = position_state(item["id"])
    if state["manual"]:
        manual_settings[index] = (float(state["depth"]), float(state["center"]), np.array(state["offsets"], dtype=np.float32))

plan = plan_room(items, masks, room_scale, manual_settings, perspective_tilt, overlap_threshold)
composite, staging_results = compose_plan(resized, plan, masks["floor"], shadow_opacity, lighting_strength)

result_column, report_column = st.columns([3, 1.4], gap="large")
with result_column:
    drag = streamlit_image_coordinates(composite, width="stretch", click_and_drag=True, cursor="grab", key="result_drag")
    st.caption("🖱️ Bir eşyanın üstüne basılı tutup sürükleyerek taşıyabilirsiniz. Eşya arka duvara doğru gittikçe perspektife göre küçülür.")
    if drag and "x1" in drag and drag.get("unix_time") != st.session_state.get("last_drag_time"):
        st.session_state["last_drag_time"] = drag.get("unix_time")
        ratio = image_width / float(drag["width"])
        start_x, start_y = drag["x1"] * ratio, drag["y1"] * ratio
        end_x, end_y = drag["x2"] * ratio, drag["y2"] * ratio
        if abs(end_x - start_x) + abs(end_y - start_y) > 3:
            dragged_index = item_at_point(plan, start_x, start_y)
            if dragged_index is None:
                st.session_state["drag_message"] = "Taşımak için bir eşyanın üstüne basılı tutup sürükleyin."
            else:
                center_x, center_y = base_center(plan.placements[dragged_index])
                target = position_from_point(masks, room_scale, center_x + end_x - start_x, center_y + end_y - start_y)
                if target is None:
                    st.session_state["drag_message"] = "Eşyanın tabanı zemin dışına bırakılamaz; zemin üzerine sürükleyin."
                else:
                    item_id = items_state[dragged_index]["id"]
                    state = position_state(item_id)
                    state.update(manual=True, depth=target[0], center=target[1])
                    forget_position_widgets(item_id)
                    st.rerun()
    if st.session_state.get("drag_message"):
        st.warning(st.session_state.pop("drag_message"), icon="⚠️")
with report_column:
    fitted = sum(1 for placement in plan.placements if placement.fits and placement.found_position)
    st.markdown(f"**{fitted} / {len(plan.placements)} eşya yerleştirildi**")
    if not scale_check.reliable and not manual_width:
        st.warning(
            "**Sonuçlar yaklaşık.** Bu fotoğrafta ölçek güvenilir değil (muhtemelen köşeden çekilmiş). "
            "Daha doğru sonuç için 3. adımda oda genişliğini elle girin.",
            icon="⚠️",
        )
    for index, placement in enumerate(plan.placements):
        if placement.fits and placement.found_position and not placement.notes:
            icon, border = "✅", "#2e7d5b"
        elif placement.fits:
            icon, border = "⚠️", "#d97706"
        else:
            icon, border = "❌", "#dc2626"
        title, _, detail = placement.message.partition(": ")
        extra = "".join(f"<div class='subtle'>⚠️ {note}</div>" for note in placement.notes)
        if placement.check is not None and placement.check.window_overlap > overlap_threshold:
            extra += f"<div class='subtle'>ℹ️ Pencerenin önüne geliyor (%{placement.check.window_overlap * 100:.0f}).</div>"
        mode = " · elle" if placement.manual else ""
        st.markdown(
            f"<div class='report-card' style='border-left:4px solid {border}'>"
            f"<div class='report-title'>{color_dot(index)}{icon} {index + 1}. {placement.item.name} · {placement.item.width_cm:.0f} cm{mode}</div>"
            f"<div><b>{title}.</b> {detail}</div>{extra}</div>",
            unsafe_allow_html=True,
        )
    if cv2.countNonZero(plan.clearance_mask):
        st.caption("Kapının önündeki ~90 cm'lik geçiş alanı boş bırakıldı.")
    st.download_button("Sonucu indir (PNG)", data=encode_png(composite), file_name="mobilyam_sigar_mi.png", mime="image/png", type="primary", width="stretch")
    st.caption(f"Bölütlendirme: {'SegFormer' if backend == 'segformer' else 'Klasik OpenCV'} · {image_width}×{image_height} px")

for note in notes:
    st.caption(f"ℹ️ {note}")
if background_removed_any:
    st.caption("ℹ️ Şeffaflığı olmayan mobilya görsellerinin arka planı k-means + GrabCut ile otomatik kaldırıldı.")

step_title(5, "Görüntü işleme adımları")
st.markdown("<div class='subtle'>Sonucun arkasındaki her aşamanın ara çıktıları.</div>", unsafe_allow_html=True)
tab_preprocess, tab_segment, tab_scale, tab_plan, tab_details = st.tabs(
    ["Ön işleme", "Yüzey bölütlendirme", "Ölçek ve ölçüm", "Yerleşim planı", "Homografi ve birleştirme"]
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
        st.caption(f"Ölçek katsayısı: {scale_factor:.3f}. CLAHE, karanlık bölgelerdeki ayrıntıyı renkleri bozmadan görünür hale getirir.")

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

with tab_scale:
    left, right = st.columns([3, 2])
    left.image(
        draw_scale_overlay(resized, masks, room_scale, plan.clearance_mask, scale_check.rows, scale_check.widths_cm, ceiling_height_cm),
        caption="Kırmızı: zemin-duvar çizgileri ve kaçış noktası · sarı: ufuk · mavi: ölçümler · kırmızı alan: kapı geçişi",
        width="stretch",
    )
    with right:
        st.markdown("**Tek görüntüden ölçüm nasıl yapılıyor?**")
        st.markdown(
            "1. Zemin maskesinin sol ve sağ kenarlarına `cv2.fitLine` ile doğru uydurulur; bu doğrular yan duvarların zeminle birleştiği çizgilerdir.\n"
            "2. İki doğrunun kesişimi **kaçış noktası**, bu noktanın satırı **ufuk çizgisi**dir.\n"
            "3. Arka duvarın tavandan zemine piksel yüksekliği, tavan yüksekliğine bölünür → o derinlikte piksel/cm.\n"
            "4. Zemindeki bir satırın ölçeği ufka uzaklığıyla doğru orantılıdır: `px/cm(y) = (y − ufuk) / kamera_yüksekliği`.\n"
            "5. Duvar çizgileri arasındaki piksel genişlik bu ölçeğe bölünerek oda genişliği bulunur."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Satır (y)": [f"{row:.0f}" for row in scale_check.rows],
                    "px/cm": [f"{room_scale.px_per_cm(row):.2f}" for row in scale_check.rows],
                    "Oda genişliği (cm)": [f"{width:.0f}" for width in scale_check.widths_cm],
                },
                index=["Arka", "Orta", "Ön"],
            ),
            width="stretch",
        )
        details = {
            "Ufuk çizgisi (y)": f"{room_scale.horizon_y:.0f} px",
            "Kaçış noktası": "bulundu" if room_scale.vanishing_point else "bulunamadı (kamera yüksekliği 150 cm varsayıldı)",
            "Arka duvar yüksekliği": f"{room_scale.back_wall_px:.0f} px" if room_scale.back_wall_px else "—",
            "Kapı yüksekliği": f"{room_scale.door_height_px:.0f} px" if room_scale.door_height_px else "kapı yok",
            "Tutarlılık oranı (en büyük / en küçük)": f"{scale_check.spread:.2f}",
        }
        st.dataframe(pd.DataFrame({"Değer": list(details.values())}, index=list(details.keys())), width="stretch")

with tab_plan:
    left, right = st.columns([3, 2])
    plan_base = overlay_masks(resized, {name: masks[name] for name in ("floor", "window", "door")}, opacity=0.2)
    left.image(draw_plan(plan_base, plan.placements, plan.clearance_mask), caption="Renkli dörtgenler: eşyaların hedef alanları (dst_pts) · dolgulu bant: taban izi", width="stretch")
    with right:
        st.markdown("**Akıllı yer bulma**")
        st.markdown(
            "Her eşya için zeminde arka duvardan öne doğru 25 derinlik × 15 yatay konum denenir. Bir aday şu koşulları sağlamalı:\n"
            "- Tabanın en az %90'ı zeminde\n"
            "- Kapı ve kapı önündeki geçiş alanıyla kesişmiyor\n"
            "- Diğer eşyaların taban izine ve önlerindeki 60 cm'lik alana girmiyor, onları fotoğrafta kapatmıyor\n"
            "- Yan duvarlarla arasında en az 5 cm var\n\n"
            "Geçen adaylar arasından duvara en yakın, ortaya yakın ve pencereyi en az kapatan seçilir. Büyük eşyalar önce yerleştirilir."
        )
        rows = []
        for index, placement in enumerate(plan.placements):
            rows.append(
                {
                    "Eşya": f"{index + 1}. {placement.item.name}",
                    "Genişlik": f"{placement.item.width_cm:.0f} cm",
                    "Sığar mı": "Evet" if placement.fits and placement.found_position else ("Yer yok" if placement.fits else "Hayır"),
                    "Sol boşluk": f"{placement.gap_left_cm:.0f} cm" if placement.quad is not None else "—",
                    "Sağ boşluk": f"{placement.gap_right_cm:.0f} cm" if placement.quad is not None else "—",
                    "Derinlik": f"{placement.depth_ratio:.2f}" if placement.quad is not None else "—",
                }
            )
        st.dataframe(pd.DataFrame(rows).set_index("Eşya"), width="stretch")

with tab_details:
    placed_indices = sorted(staging_results)
    if not placed_indices:
        st.info("Yerleştirilen eşya yok.")
    else:
        detail_labels = [f"{index + 1}. {plan.placements[index].item.name}" for index in placed_indices]
        detail_label = st.selectbox("Eşya", detail_labels, key="detail_item")
        detail_index = placed_indices[detail_labels.index(detail_label)]
        staging = staging_results[detail_index]
        first, second, third = st.columns(3)
        first.image(checkerboard_preview(plan.placements[detail_index].item.image), caption="Kaynak mobilya (RGBA)", width="stretch")
        second.image(checkerboard_preview(staging.adjusted_furniture), caption="Işık uyumu sonrası", width="stretch")
        third.image((staging.shadow_alpha / max(float(staging.shadow_alpha.max()), 1e-6) * 255).astype(np.uint8), caption="Temas gölgesi maskesi", width="stretch")
        st.markdown("**Homografi matrisi (3×3)**: kaynak köşeleri hedef dörtgene eşler")
        st.code(format_homography(staging.homography), language="text")
        st.dataframe(
            pd.DataFrame(np.round(plan.placements[detail_index].quad, 1), columns=["x", "y"], index=[f"P{i + 1} {CORNER_NAMES[i]}" for i in range(4)]),
            width="stretch",
        )
