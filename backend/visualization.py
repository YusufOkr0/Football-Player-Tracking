"""Gerçek saha koordinatlarından ısı haritaları."""

import numpy as np


def draw_pitch(cv2):
    image = np.full((512, 800, 3), (37, 64, 28), dtype=np.uint8)
    for stripe in range(10):
        x1, x2 = round(41 + stripe * 718 / 10), round(41 + (stripe + 1) * 718 / 10)
        image[38:475, x1:x2] = (46, 88, 35) if stripe % 2 else (41, 79, 30)
    return draw_pitch_lines(cv2, image)


def draw_pitch_lines(cv2, image):
    color = (210, 230, 220)
    cv2.rectangle(image, (41, 38), (759, 474), color, 2)
    cv2.line(image, (400, 38), (400, 474), color, 2)
    cv2.ellipse(image, (400, 256), (63, 59), 0, 0, 360, color, 2)
    cv2.circle(image, (400, 256), 3, color, -1)
    for left in (True, False):
        edge = 41 if left else 759
        direction = 1 if left else -1
        for depth, half_height in ((113, 129), (38, 59)):  # 105×68 m ölçeğinde
            cv2.rectangle(image, (min(edge, edge + direction * depth), 256 - half_height),
                          (max(edge, edge + direction * depth), 256 + half_height), color, 2)
        cv2.circle(image, (edge + direction * 75, 256), 3, color, -1)
        cv2.ellipse(image, (edge + direction * 75, 256), (63, 59), 0,
                    -53 if left else 127, 53 if left else 233, color, 2)
        cv2.rectangle(image, (edge - 13 if left else edge, 232),
                      (edge if left else edge + 13, 280), color, 2)
    return image


def save_heatmap(cv2, folder, name, density, scale=None):
    pitch = draw_pitch(cv2)
    smooth = cv2.GaussianBlur(density, (0, 0), 15)
    maximum = smooth.max() if scale is None else scale
    if maximum > 0:
        values = np.uint8(np.clip(smooth / maximum, 0, 1) * 255)
        colors = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)
        alpha = (values.astype(np.float32) / 255 * .8)[..., None]
        area = pitch[38:474, 41:759]
        area[:] = np.uint8(area * (1 - alpha) + colors * alpha)
    draw_pitch_lines(cv2, pitch)
    if not cv2.imwrite(str(folder / name), pitch):
        raise OSError("Isı haritası kaydedilemedi.")


def save_tactical_images(cv2, folder, density, team_density=None):
    save_heatmap(cv2, folder, "heatmap.png", density)
    if team_density is not None:
        # Takımlar aynı ölçeği paylaşır: renk şiddetleri karşılaştırılabilir.
        scale = max(cv2.GaussianBlur(value, (0, 0), 15).max() for value in team_density.values())
        for team, value in team_density.items():
            save_heatmap(cv2, folder, f"heatmap_team_{team}.png", value, scale)
