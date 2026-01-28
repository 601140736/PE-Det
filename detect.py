import os
import cv2

def visualize_vis_and_inf_from_txt(
    vis_folder: str,
    inf_folder: str,
    txt_folder: str,
    vis_save_folder: str,
    inf_save_folder: str,
    class_names: list,
    colors: dict
):
    """
    同时可视化可见光和红外光检测结果。
    - vis_folder: 可见光图片所在文件夹（文件名不带 'ir'）
    - inf_folder: 红外光图片所在文件夹（文件名同 vis_folder，不带 'ir'）
    - txt_folder: 保存 TXT 的文件夹（可见光对应 '0001.txt'，红外光对应 '0001ir.txt'）
    - vis_save_folder: 可见光可视化图保存目录
    - inf_save_folder: 红外光可视化图保存目录
    - class_names: ['person','bike','car'] 之类的类别名列表
    - colors: 每个类别对应的 BGR 颜色映射，比如 {'person': (31,119,180), ...}
    """

    os.makedirs(vis_save_folder, exist_ok=True)
    os.makedirs(inf_save_folder, exist_ok=True)

    img_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    vis_img_list = sorted([
        fn for fn in os.listdir(vis_folder)
        if fn.lower().endswith(img_extensions)
    ])

    for idx, vis_name in enumerate(vis_img_list, start=1):
        # ------------------ 处理可见光 ------------------
        vis_path = os.path.join(vis_folder, vis_name)            # e.g. ".../FLIR_10174.jpg"
        base, ext = os.path.splitext(vis_name)                   # base="FLIR_10174", ext=".jpg"
        txt_vis_path = os.path.join(txt_folder, f"{base}.txt")    # 对应可见光 TXT: ".../FLIR_10174.txt"

        vis_img = cv2.imread(vis_path)
        if vis_img is None:
            print(f"[WARNING] 无法读取可见光图: {vis_path}，跳过。")
        else:
            if os.path.exists(txt_vis_path):
                draw_boxes_from_txt(vis_img, txt_vis_path, class_names, colors)
            else:
                print(f"[WARNING] 未找到可见光 TXT: {txt_vis_path}，原图将直接保存。")

            vis_save_path = os.path.join(vis_save_folder, vis_name)
            cv2.imwrite(vis_save_path, vis_img)
            print(f"[{idx}] 已保存 可见光 可视化: {vis_save_path}")

        # ------------------ 处理红外光 ------------------
        # 红外图片文件名与可见光相同，不带 'ir'
        inf_image_name = vis_name                                   # e.g. "FLIR_10174.jpg"
        inf_path = os.path.join(inf_folder, inf_image_name)         # e.g. ".../image/test/FLIR_10174.jpg"
        # 红外 TXT 文件名在末尾加 'ir'
        txt_inf_path = os.path.join(txt_folder, f"{base}ir.txt")    # e.g. ".../FLIR_10174ir.txt"

        inf_img = cv2.imread(inf_path)
        if inf_img is None:
            print(f"[WARNING] 无法读取红外光图: {inf_path}，跳过。")
        else:
            if os.path.exists(txt_inf_path):
                draw_boxes_from_txt(inf_img, txt_inf_path, class_names, colors)
            else:
                print(f"[WARNING] 未找到红外光 TXT: {txt_inf_path}，原图将直接保存。")

            inf_save_path = os.path.join(inf_save_folder, inf_image_name)
            cv2.imwrite(inf_save_path, inf_img)
            print(f"[{idx}] 已保存 红外光 可视化: {inf_save_path}")

    print("✔ 所有 可见光 & 红外光 可视化 已保存。")


def draw_boxes_from_txt(
    image: 'numpy.ndarray',
    txt_path: str,
    class_names: list,
    colors: dict
):
    """
    从给定 TXT 文件中读取每行检测信息，解析出 bbox 和类别、置信度，
    然后在传入的 image 上绘制框 + 类别 + 置信度。

    支持两种常见格式：
    1. (class, xc, yc, w, h, conf)  -- YOLOv8 默认 (归一化框 + 置信度)
    2. (class, conf, x1, y1, x2, y2) -- 手动导出的像素坐标 + 置信度
    """
    h_img, w_img = image.shape[:2]

    with open(txt_path, 'r') as f:
        lines = f.read().strip().splitlines()

    for line in lines:
        parts = line.split()
        if len(parts) == 6:
            # 判断第二列是否在 [0,1] 区间，如果是就认为是 YOLOv8 默认格式 (xc, yc, w, h, conf)
            try:
                val2 = float(parts[2])
            except ValueError:
                continue

            if 0.0 <= val2 <= 1.0:
                # 格式 (class, xc, yc, w, h, conf)
                cls_idx = int(parts[0])
                xc = float(parts[1]); yc = float(parts[2])
                w_norm = float(parts[3]); h_norm = float(parts[4])
                conf = float(parts[5])

                box_w = w_norm * w_img
                box_h = h_norm * h_img
                cx = xc * w_img
                cy = yc * h_img
                x1 = int(cx - box_w / 2)
                y1 = int(cy - box_h / 2)
                x2 = int(cx + box_w / 2)
                y2 = int(cy + box_h / 2)
            else:
                # 格式 (class, conf, x1, y1, x2, y2)
                cls_idx = int(parts[0])
                conf = float(parts[1])
                x1 = int(float(parts[2])); y1 = int(float(parts[3]))
                x2 = int(float(parts[4])); y2 = int(float(parts[5]))
        elif len(parts) == 5:
            # 格式 (class, xc, yc, w, h)   -- 没有置信度
            cls_idx = int(parts[0])
            xc = float(parts[1]); yc = float(parts[2])
            w_norm = float(parts[3]); h_norm = float(parts[4])
            conf = None

            box_w = w_norm * w_img
            box_h = h_norm * h_img
            cx = xc * w_img
            cy = yc * h_img
            x1 = int(cx - box_w / 2)
            y1 = int(cy - box_h / 2)
            x2 = int(cx + box_w / 2)
            y2 = int(cy + box_h / 2)
        else:
            # 其他列数不符合预期，跳过
            continue

        # 边界检查
        x1 = max(0, min(x1, w_img - 1))
        y1 = max(0, min(y1, h_img - 1))
        x2 = max(0, min(x2, w_img - 1))
        y2 = max(0, min(y2, h_img - 1))

        class_name = class_names[cls_idx] if 0 <= cls_idx < len(class_names) else "Unknown"
        label_text = f"{class_name} {conf:.2f}" if conf is not None else f"{class_name}"
        color = colors.get(class_name, (255, 255, 255))

        # 画检测框
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=2)

        # 文字背景
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        (w_text, h_text), _ = cv2.getTextSize(label_text, font, font_scale, font_thickness)

        txt_x1 = x1
        txt_y1 = y1 - h_text - 4
        if txt_y1 < 0:
            txt_y1 = y1 + 4
        txt_x2 = x1 + w_text + 4
        txt_y2 = txt_y1 + h_text + 4

        cv2.rectangle(image, (txt_x1, txt_y1), (txt_x2, txt_y2), color, thickness=-1)
        text_org = (txt_x1 + 2, txt_y1 + h_text + 1)
        cv2.putText(image, label_text, text_org, font, font_scale, (255, 255, 255), font_thickness, lineType=cv2.LINE_AA)


if __name__ == "__main__":
    VIS_FOLDER = r"C:\Users\13270\Desktop\dual-yolo\sp-base-dual\sp-base-dual\datasets\M3FD\images\test"
    INF_FOLDER = r"C:\Users\13270\Desktop\dual-yolo\sp-base-dual\sp-base-dual\datasets\M3FD\image\test"
    TXT_FOLDER = r"C:\Users\13270\Desktop\dual-yolo\sp-base-dual\sp-base-dual\datasets\M3FD\labels"
    VIS_SAVE_FOLDER = r"C:\Users\13270\Desktop\dual-yolo\sp-base-dual\sp-base-dual\runs\detect\oursm4\vis_results"
    INF_SAVE_FOLDER = r"C:\Users\13270\Desktop\dual-yolo\sp-base-dual\sp-base-dual\runs\detect\oursm4\inf_results"

    CLASS_NAMES = ['People', 'Car', 'Bus', 'Lamp', 'Motorcycle', 'Truck']
    COLORS = {
        'People': (180, 119, 31),
        'Car': (7, 123, 225),
        'Bus': (44, 160, 44),
        'Lamp': (35, 34, 213),
        'Motorcycle': (189, 103, 148),
        'Truck': (75, 86, 140),
    }

    visualize_vis_and_inf_from_txt(
        vis_folder=VIS_FOLDER,
        inf_folder=INF_FOLDER,
        txt_folder=TXT_FOLDER,
        vis_save_folder=VIS_SAVE_FOLDER,
        inf_save_folder=INF_SAVE_FOLDER,
        class_names=CLASS_NAMES,
        colors=COLORS
    )

