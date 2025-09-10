"""
Authors:
- Yingqi Jia (yingqij2@illinois.edu)
- Ke Liu (liuke@pku.edu.cn)
- Xiaojia Shelly Zhang (zhangxs@illinois.edu)

Sponsor:
- David C. Crawford Faculty Scholar Award from the Department of Civil and
  Environmental Engineering and Grainger College of Engineering at the
  University of Illinois

Citations:
- Jia, Y., Liu, K., Zhang, X.S., 2024. Modulate stress distribution with
  bio-inspired irregular architected materials towards optimal tissue support.
  Nature Communications 15, 4072. https://doi.org/10.1038/s41467-024-47831-2
- Jia, Y., Liu, K., Zhang, X.S., 2024. Topology optimization of irregular
  multiscale structures with tunable responses using a virtual growth rule.
  Computer Methods in Applied Mechanics and Engineering 425, 116864.
  https://doi.org/10.1016/j.cma.2024.116864
"""

import numpy as np


block_library = {  # Pixel representation
    # y
    # ↑
    # O → x
    "corner": np.array([
        [0, 1, 0],
        [0, 1, 1],
        [0, 0, 0],
    ]).astype(int),
    "cross": np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ]).astype(int),
    "sine_cross": np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ]).astype(int),
    "line": np.array([
        [0, 0, 0],
        [1, 1, 1],
        [0, 0, 0],
    ]).astype(int),
    "t": np.array([
        [0, 0, 0],
        [1, 1, 1],
        [0, 1, 0],
    ]).astype(int),
    "sine_t": np.array([
        [0, 0, 0],
        [1, 1, 1],
        [0, 1, 0],
    ]).astype(int),
    "skew": np.array([
        [0, 0, 0],
        [1, 1, 1],
        [0, 0, 0],
    ]).astype(int),
    "v": np.array([
        [0, 0, 0],
        [1, 0, 1],
        [0, 1, 0],
    ]).astype(int),
    "x": np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ]).astype(int),
    "empty": np.array([
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]).astype(int),
}

def generate_sine_line_block(d=1, m=6, n=0, cycles=2, amp_ratio=0.3):
    """
    使用正弦波上下边界的构建块（替代 line）
    d: 半高度
    m: 半长度
    cycles: 正弦波周期数
    amp_ratio: 振幅占 d 的比例（比如 0.3 表示上下边界在 ±d 附近轻微起伏）
    """
    x = np.linspace(-m, m, 100)
    amp = d * amp_ratio

    # 正弦起伏：基于 d ± sin(x)
    y_top = d + amp * np.sin(2 * np.pi * cycles * x / (2 * m))
    y_bot = -d + amp * np.sin(2 * np.pi * cycles * x / (2 * m))

    nodes_top = np.stack([x, y_top, np.zeros_like(x)], axis=1)
    nodes_bot = np.stack([x[::-1], y_bot[::-1], np.zeros_like(x)], axis=1)
    nodes = np.concatenate([nodes_top, nodes_bot], axis=0)

    # 构建 QUAD 元素（上下连接）
    elements = []
    num_pts = len(x)
    for i in range(num_pts - 1):
        a = i
        b = i + 1
        c = 2 * num_pts - 2 - i
        d_ = 2 * num_pts - 1 - i
        elements.append([4, a, b, c, d_])
    elements = np.array(elements)

    cell_types = np.ones(len(elements)) * 9  # 9 = VTK_QUAD

    return {
        "nodes": nodes.astype(float),
        "elements": elements,
        "cell_types": cell_types,
    }



def generate_wave_cross(d=1.0, m=6.0, n=0,  cycles=2, amp_ratio=0.3, num_pts=100):
    amp = d * amp_ratio
    nodes = []
    elements = []

    def generate_sine_strip(x_range, y_center, width, axis='x'):
        """
        在固定中心线的两侧，生成上下正弦边界的四边形 strip（类似 line 构建块）
        x_range: 起止点 (start, end) 沿主方向
        y_center: 中心线固定坐标（沿副方向）
        width: 宽度（副方向）
        axis: 'x' 沿x方向展开，y起伏；'y' 沿y方向展开，x起伏
        """
        if axis == 'x':
            x = np.linspace(x_range[0], x_range[1], num_pts)
            phase = np.pi * cycles * (x - x[0]) / (x[-1] - x[0])
            y_top = y_center + width/2 + amp * np.sin(phase)
            y_bot = y_center - width/2 + amp * np.sin(phase)
            top = np.stack([x, y_top, np.zeros_like(x)], axis=1)
            bot = np.stack([x[::-1], y_bot[::-1], np.zeros_like(x)], axis=1)
        else:
            y = np.linspace(x_range[0], x_range[1], num_pts)
            phase = np.pi * cycles * (y - y[0]) / (y[-1] - y[0])
            x_right = y_center + width/2 + amp * np.sin(phase)
            x_left = y_center - width/2 + amp * np.sin(phase)
            top = np.stack([x_right, y, np.zeros_like(y)], axis=1)
            bot = np.stack([x_left[::-1], y[::-1], np.zeros_like(y)], axis=1)

        coords = np.concatenate([top, bot], axis=0)
        base = len(nodes)
        nodes.extend(coords.tolist())

        quads = []
        for i in range(num_pts - 1):
            a = base + i
            b = base + i + 1
            c = base + 2 * num_pts - 2 - i
            d_ = base + 2 * num_pts - 1 - i
            quads.append([4, a, b, c, d_])
        return quads

    # 四个臂（使用 sine strip）
    elements += generate_sine_strip(x_range=(-m, -d), y_center=0, width=2*d, axis='x')  # left
    elements += generate_sine_strip(x_range=(d, m), y_center=0, width=2*d, axis='x')    # right
    elements += generate_sine_strip(x_range=(d, m), y_center=0, width=2*d, axis='y')    # top
    elements += generate_sine_strip(x_range=(-m, -d), y_center=0, width=2*d, axis='y')  # bottom

    # 中心矩形块（保持不动）
    center_pts = [
        [-d, d, 0],
        [-d, -d, 0],
        [d, -d, 0],
        [d, d, 0],
    ]
    center_ids = [len(nodes) + i for i in range(4)]
    nodes.extend(center_pts)
    elements.append([4] + center_ids)

    nodes = np.array(nodes)
    elements = np.array(elements)
    cell_types = np.ones(len(elements)) * 9  # VTK_QUAD

    return {
        "nodes": nodes.astype(float),
        "elements": elements,
        "cell_types": cell_types,
    }


def _generate_sine_strip(x_range, y_center, width,
                         axis='x', cycles=2, amp=0.3, num_pts=100,
                         node_buf=None, elem_buf=None,
                         y_shift_start=0.0, y_shift_end=0.0):
    """
    在固定中心线两侧生成正弦波形的四边形 strip，并允许 y 方向线性偏移。
    * axis='x' → 沿 x 方向展开，y 方向起伏
    * axis='y' → 沿 y 方向展开，x 方向起伏
    """
    if axis == 'x':
        x = np.linspace(*x_range, num_pts)
        phase = np.pi * cycles * (x - x[0]) / (x[-1] - x[0])
        # 沿 x 方向线性插值偏移
        y_shift = np.linspace(y_shift_start, y_shift_end, num_pts)

        y_top = y_center + width/2 + amp * np.sin(phase) + y_shift
        y_bot = y_center - width/2 + amp * np.sin(phase) + y_shift

        top = np.stack([x, y_top, np.zeros_like(x)], axis=1)
        bot = np.stack([x[::-1], y_bot[::-1], np.zeros_like(x)], axis=1)
    else:  # axis == 'y'
        y = np.linspace(*x_range, num_pts)
        phase = np.pi * cycles * (y - y[0]) / (y[-1] - y[0])
        x_r = y_center + width/2 + amp * np.sin(phase)
        x_l = y_center - width/2 + amp * np.sin(phase)
        top = np.stack([x_r, y, np.zeros_like(y)], axis=1)
        bot = np.stack([x_l[::-1], y[::-1], np.zeros_like(y)], axis=1)

    coords = np.concatenate([top, bot], axis=0)
    base = len(node_buf)
    node_buf.extend(coords.tolist())

    for i in range(num_pts - 1):
        a, b = base + i, base + i + 1
        c = base + 2 * num_pts - 2 - i
        d_ = base + 2 * num_pts - 1 - i
        elem_buf.append([4, a, b, c, d_])


def generate_wave_t(d=1.0, m=6.0, n=0.25,
                    cycles=2, amp_ratio=0.3, num_pts=100):
    """
    生成曲线化（正弦化）的 T 形构建块，并允许中心矩形整体上移 n。
    """
    amp = d * amp_ratio
    nodes, elements = [], []

    # 1) 横杆左右两臂：中心端上移 n，远端不变
    _generate_sine_strip(x_range=(-m, -d), y_center=0,
                         width=2*d, axis='x',
                         cycles=cycles, amp=amp, num_pts=num_pts,
                         node_buf=nodes, elem_buf=elements,
                         y_shift_start=0.0, y_shift_end=n)

    _generate_sine_strip(x_range=(m, d), y_center=0,
                         width=2*d, axis='x',
                         cycles=cycles, amp=amp, num_pts=num_pts,
                         node_buf=nodes, elem_buf=elements,
                         y_shift_start=0.0, y_shift_end=n)

    # 2) 竖臂（保持在 y=0 不动）
    _generate_sine_strip(x_range=(-m, -d+n), y_center=0,
                         width=2*d, axis='y',
                         cycles=cycles, amp=amp, num_pts=num_pts,
                         node_buf=nodes, elem_buf=elements)

    # 3) 中心矩形整体上移 n
    center_pts = [
        [-d,  d + n, 0],
        [-d, -d + n, 0],
        [ d, -d + n, 0],
        [ d,  d + n, 0],
    ]
    center_ids = [len(nodes) + i for i in range(4)]
    nodes.extend(center_pts)
    elements.append([4] + center_ids)

    return {
        "nodes":      np.asarray(nodes, dtype=float),
        "elements":   np.array(elements, dtype=object),  # 长度不统一 → 用 object
        "cell_types": np.full(len(elements), 9, dtype=int),
    }



# def _generate_sine_strip(x_range, y_center, width,
#                          axis='x', cycles=2, amp=0.3, num_pts=100,
#                          node_buf=None, elem_buf=None):
#     """
#     在固定中心线两侧生成正弦波形的四边形 strip。
#     * axis='x'  →  沿 x 方向展开，y 方向起伏
#     * axis='y'  →  沿 y 方向展开，x 方向起伏
#     """
#     if axis == 'x':
#         x = np.linspace(*x_range, num_pts)
#         phase = np.pi * cycles * (x - x[0]) / (x[-1] - x[0])
#
#         y_top = y_center + width/2 + amp * np.sin(phase)
#         y_bot = y_center - width/2 + amp * np.sin(phase)
#         top = np.stack([x, y_top, np.zeros_like(x)], axis=1)
#         bot = np.stack([x[::-1], y_bot[::-1], np.zeros_like(x)], axis=1)
#     else:                                # axis == 'y'
#         y = np.linspace(*x_range, num_pts)
#         phase = np.pi * cycles * (y - y[0]) / (y[-1] - y[0])
#         x_r = y_center + width/2 + amp * np.sin(phase)
#         x_l = y_center - width/2 + amp * np.sin(phase)
#         top = np.stack([x_r, y, np.zeros_like(y)], axis=1)
#         bot = np.stack([x_l[::-1], y[::-1], np.zeros_like(y)], axis=1)
#
#     coords = np.concatenate([top, bot], axis=0)
#     base = len(node_buf)
#     node_buf.extend(coords.tolist())
#
#     for i in range(num_pts - 1):
#         a, b = base + i, base + i + 1
#         c = base + 2 * num_pts - 2 - i
#         d_ = base + 2 * num_pts - 1 - i
#         elem_buf.append([4, a, b, c, d_])
#
# def generate_wave_t(d=1.0, m=6.0, n=0.0,
#                     cycles=2, amp_ratio=0.3, num_pts=100):
#     """
#     生成曲线化（正弦化）的 T 形构建块。
#
#     参数与旧版保持一致：
#         d : 横杆/立柱半厚度
#         m : 横杆从中心到最外侧的长度
#         n : 立柱（竖臂）相对横杆的上移量（与原代码兼容）
#     """
#     amp = d * amp_ratio
#     nodes, elements = [], []
#
#     # 1) 横杆左右两臂
#     _generate_sine_strip(x_range=(-m, -d), y_center=0,
#                          width=2*d, axis='x',
#                          cycles=cycles, amp=amp, num_pts=num_pts,
#                          node_buf=nodes, elem_buf=elements)
#
#     _generate_sine_strip(x_range=(d, m), y_center=0,
#                          width=2*d, axis='x',
#                          cycles=cycles, amp=amp, num_pts=num_pts,
#                          node_buf=nodes, elem_buf=elements)
#
#     # 2) 竖臂（向下）
#     _generate_sine_strip(x_range=(-m, -d ), y_center=0,
#                          width=2*d, axis='y',
#                          cycles=cycles, amp=amp, num_pts=num_pts,
#                          node_buf=nodes, elem_buf=elements)
#
#     # 3) 中心矩形（保持直线，确保拼接精度）
#     center_pts = [
#         [-d,  d, 0],
#         [-d, -d, 0],
#         [ d, -d, 0],
#         [ d,  d, 0],
#     ]
#     center_ids = [len(nodes) + i for i in range(4)]
#     nodes.extend(center_pts)
#     elements.append([4] + center_ids)
#
#     return {
#         "nodes":      np.asarray(nodes, dtype=float),
#         "elements":   np.asarray(elements, dtype=int),
#         "cell_types": np.full(len(elements), 9, dtype=int),   # VTK_QUAD
#     }




# def generate_wave_cross(d=1.0, m=6.0, n=0, cycles=2, amp_ratio=0.3, num_pts=100):
#     amp = d * amp_ratio
#     nodes = []
#     elements = []
#
#     def generate_sine_strip(x_range, y_center, width, axis='x'):
#         """
#         沿指定方向生成一条正弦 strip（中心线为 y_center 或 x_center）
#         """
#         if axis == 'x':
#             x = np.linspace(x_range[0], x_range[1], num_pts)
#             phase = np.pi * cycles * (x - x[0]) / (x[-1] - x[0])
#             y_top = y_center + width / 2 + amp * np.sin(phase)
#             y_bot = y_center - width / 2 + amp * np.sin(phase)
#             top = np.stack([x, y_top, np.zeros_like(x)], axis=1)
#             bot = np.stack([x[::-1], y_bot[::-1], np.zeros_like(x)], axis=1)
#         else:
#             y = np.linspace(x_range[0], x_range[1], num_pts)
#             phase = np.pi * cycles * (y - y[0]) / (y[-1] - y[0])
#             x_right = y_center + width / 2 + amp * np.sin(phase)
#             x_left = y_center - width / 2 + amp * np.sin(phase)
#             top = np.stack([x_right, y, np.zeros_like(y)], axis=1)
#             bot = np.stack([x_left[::-1], y[::-1], np.zeros_like(y)], axis=1)
#
#         coords = np.concatenate([top, bot], axis=0)
#         base = len(nodes)
#         nodes.extend(coords.tolist())
#
#         quads = []
#         for i in range(num_pts - 1):
#             a = base + i
#             b = base + i + 1
#             c = base + 2 * num_pts - 2 - i
#             d_ = base + 2 * num_pts - 1 - i
#             quads.append([4, a, b, c, d_])
#         return quads
#
#     # 添加一个水平臂（从 -m 到 m，y=0 处展开）
#     elements += generate_sine_strip(x_range=(-m, m), y_center=0, width=2*d, axis='x')
#
#     # 添加一个竖直臂（从 -m 到 m，x=0 处展开）
#     elements += generate_sine_strip(x_range=(-m, m), y_center=0, width=2*d, axis='y')
#
#     # 不添加中心块
#
#     nodes = np.array(nodes)
#     elements = np.array(elements)
#     cell_types = np.ones(len(elements)) * 9  # VTK_QUAD
#
#     return {
#         "nodes": nodes.astype(float),
#         "elements": elements.astype(int),
#         "cell_types": cell_types,
#     }

# def generate_wave_t(d=1.0, m=6.0, n=0.0, cycles=2, amp_ratio=0.3, num_pts=100):
#     """
#     生成一个曲线化的 T 构建块：包含顶部横臂 + 竖直向下的主臂，边界可拼接，去除中间矩形块。
#     - d: 半宽度（横臂和竖臂宽度）
#     - m: 臂长度（从中心到端点的长度）
#     - n: 中心上移高度偏移（与已有T块保持一致）
#     - cycles: 正弦波周期数
#     - amp_ratio: 正弦波振幅占 d 的比例
#     """
#     amp = d * amp_ratio
#     nodes = []
#     elements = []
#
#     def generate_sine_strip(x_range, y_center, width, axis='x'):
#         if axis == 'x':
#             x = np.linspace(x_range[0], x_range[1], num_pts)
#             phase = np.pi * cycles * (x - x[0]) / (x[-1] - x[0])
#             y_top = y_center + width / 2 + amp * np.sin(phase)
#             y_bot = y_center - width / 2 + amp * np.sin(phase)
#             top = np.stack([x, y_top, np.zeros_like(x)], axis=1)
#             bot = np.stack([x[::-1], y_bot[::-1], np.zeros_like(x)], axis=1)
#         else:
#             y = np.linspace(x_range[0], x_range[1], num_pts)
#             phase = np.pi * cycles * (y - y[0]) / (y[-1] - y[0])
#             x_right = y_center + width / 2 + amp * np.sin(phase)
#             x_left = y_center - width / 2 + amp * np.sin(phase)
#             top = np.stack([x_right, y, np.zeros_like(y)], axis=1)
#             bot = np.stack([x_left[::-1], y[::-1], np.zeros_like(y)], axis=1)
#
#         coords = np.concatenate([top, bot], axis=0)
#         base = len(nodes)
#         nodes.extend(coords.tolist())
#
#         quads = []
#         for i in range(num_pts - 1):
#             a = base + i
#             b = base + i + 1
#             c = base + 2 * num_pts - 2 - i
#             d_ = base + 2 * num_pts - 1 - i
#             quads.append([4, a, b, c, d_])
#         return quads
#
#     # 顶部横臂（中心为 y = d + n，延伸左右）
#     elements += generate_sine_strip(x_range=(-m, m), y_center=0, width=2*d, axis='x')
#
#     # 竖直主臂（从 y = -m 到 y = d + n，沿 y 方向）
#     elements += generate_sine_strip(x_range=(-m, 0), y_center=0, width=2*d, axis='y')
#
#     # 不生成中心块
#
#     nodes = np.array(nodes)
#     elements = np.array(elements)
#     cell_types = np.ones(len(elements)) * 9  # VTK_QUAD
#
#     return {
#         "nodes": nodes.astype(float),
#         "elements": elements.astype(int),
#         "cell_types": cell_types,
#     }


def generate_zigzag_line_block(d=1.0, m=6.0, n=0.0, cycles=4, amp_ratio=1.0, offset=-0.75):
    """
    生成一个严格锯齿化的 line 构建块，确保：
    - 左右边界点为 (-m, ±d) 和 (m, ±d)
    - 中间区域呈锯齿波（±amp）
    - 上下边界节点数量相等、边界拼接一致
    - 图形上移 offset 单位
    """
    num_peaks = cycles * 2
    x_inner = np.linspace(-m, m, num_peaks + 1)
    amp = d * amp_ratio

    # 生成 zigzag 之字折线（上下边界）
    y_top = d + amp * np.array([1 if i % 2 == 0 else -1 for i in range(len(x_inner))]) + offset
    y_bot = -d + amp * np.array([1 if i % 2 == 0 else -1 for i in range(len(x_inner))]) + offset

    nodes_top = np.stack([x_inner, y_top, np.zeros_like(x_inner)], axis=1)
    nodes_bot = np.stack([x_inner[::-1], y_bot[::-1], np.zeros_like(x_inner)], axis=1)
    mid_nodes = np.concatenate([nodes_top, nodes_bot], axis=0)

    # 固定左右边界点（必须保持原始坐标不变）
    left_top = np.array([[-m, d + offset, 0]])
    left_bot = np.array([[-m, -d + offset, 0]])
    right_top = np.array([[m, d + offset, 0]])
    right_bot = np.array([[m, -d + offset, 0]])

    nodes = np.vstack([left_bot, left_top, mid_nodes, right_top, right_bot])

    # 面片构造（中间区域 quad strips）
    elements = []
    num_pts = len(x_inner)
    offset = 2  # 前两个是左边界点
    for i in range(num_pts - 1):
        a = offset + i
        b = offset + i + 1
        c = offset + 2 * num_pts - 2 - i
        d_ = offset + 2 * num_pts - 1 - i
        elements.append([4, a, b, c, d_])

    # 左右边界 quad（封闭）
    # 左边界
    elements.append([4, 0, 1, offset, offset + 2 * num_pts - 1])
    # 右边界
    elements.append([4, offset + num_pts - 1, offset + num_pts,
                     len(nodes) - 2, len(nodes) - 1])

    elements = np.array(elements)
    cell_types = np.ones(len(elements)) * 9

    return {
        "nodes": nodes.astype(float),
        "elements": elements,
        "cell_types": cell_types,
    }







def block_library_elem(d=1, m=6, n=0, w=4, n_segments=10, cycles=2, width=2.0, offset=-0.2):
    """
    Element representation of blocks for plotting only.
    Inputs:
        d: One half thickness of the arm.
        m: Length of the arm.
        n: Offset of the center.
    """
    
    block = {
        # y
        # ↑
        # O → x
        "corner": {
            "nodes": np.array([
                [-d, m, 0],
                [d, m, 0],
                [m, d, 0],
                [m, -d, 0],
                [d-n+d*n/m, d-n+d*n/m, 0],
                [-(m*n+d*(m+n))/m, -(m*n+d*(m+n))/m, 0],
            ]).astype(float),
            "elements": np.array([
                [4, 0, 5, 4, 1],
                [4, 4, 5, 3, 2],
            ]),
            "cell_types": np.ones(2) * 9,
        },
        "cross": {
            "nodes": np.array([
                [-d, d, 0],
                [-d, -d, 0],
                [d, -d, 0],
                [d, d, 0],
                [-m, d, 0],
                [-m, -d, 0],
                [-d, -m, 0],
                [d, -m, 0],
                [m, -d, 0],
                [m, d, 0],
                [d, m, 0],
                [-d, m, 0],
            ]).astype(float),
            "elements": np.array([
                [4, 0, 1, 2, 3],
                [4, 0, 4, 5, 1],
                [4, 1, 6, 7, 2],
                [4, 3, 2, 8, 9],
                [4, 0, 3, 10, 11],
            ]),
            "cell_types": np.ones(5) * 9,
        },
        # "line": {
        #     "nodes": np.array([
        #         [m, d, 0],
        #         [-m, d, 0],
        #         [-m, -d, 0],
        #         [m, -d, 0],
        #     ]).astype(float),
        #     "elements": np.array([
        #         [4, 0, 1, 2, 3],
        #     ]),
        #     "cell_types": np.ones(1) * 9,
        # },
        "line": generate_sine_line_block(d=d, m=m, n=n, cycles=2, amp_ratio=0.9),
        "sine_cross": generate_wave_cross(d=d, m=m, n=n, cycles=2, amp_ratio=0.4, num_pts=100),
        "sine_t":   generate_wave_t(d=d, m=m, n=n, cycles=cycles, amp_ratio=0.4),
        "skew": {
            "nodes": np.array([
                [m, d, 0],
                [-m, d, 0],
                [-m, -d, 0],
                [m, -d, 0],
            ]).astype(float),
            "elements": np.array([
                [4, 0, 1, 2, 3],
            ]),
            "cell_types": np.ones(1) * 9,
        }, # line化
        # "skew": {
        #     "nodes": np.array([
        #         [m, d, 0],
        #         [d, m, 0],
        #         [-d, m, 0],
        #         [m, -d, 0],
        #     ]).astype(float),
        #     "elements": np.array([
        #         [4, 0, 1, 2, 3],
        #     ]),
        #     "cell_types": np.ones(1) * 9,
        # },
        "t": {
            "nodes": np.array([
                [-d, d+n, 0],
                [-d, -d+n, 0],
                [d, -d+n, 0],
                [d, d+n, 0],
                [-m, d, 0],
                [-m, -d, 0],
                [m, d, 0],
                [m, -d, 0],
                [-d, -m, 0],
                [d, -m, 0],
            ]).astype(float),
            "elements": np.array([
                [4, 0, 1, 2, 3],
                [4, 4, 5, 1, 0],
                [4, 3, 2, 7, 6],
                [4, 1, 8, 9, 2],
            ]),
            "cell_types": np.ones(4) * 9,
        },
        "v": {
            "nodes": np.array([
                [-d, -m+2*d, 0],
                [-d, -m, 0],
                [d, -m, 0],
                [d, -m+2*d, 0],
                [-m, d, 0],
                [-m, -d, 0],
                [m, d, 0],
                [m, -d, 0],
            ]).astype(float),
            "elements": np.array([
                [4, 0, 1, 2, 3],
                [4, 4, 5, 1, 0],
                [4, 3, 2, 7, 6],
            ]),
            "cell_types": np.ones(3) * 9,
        },
        # "v": {
        #     "nodes": np.array([
        #         [x, d if (i % 2 == 0) else -d + 2 * d / n_segments, 0] for i, x in enumerate(np.linspace(-m, m, n_segments + 1))
        #     ] + [
        #         [x, -d if (i % 2 == 0) else d - 2 * d / n_segments, 0] for i, x in enumerate(np.linspace(-m, m, n_segments + 1))
        #     ]).astype(float),
        #     "elements": np.array([
        #         [4, i, i+1, n_segments+1+i+1, n_segments+1+i] for i in range(n_segments)
        #     ]),
        #     "cell_types": np.ones(n_segments) * 9,
        # }, # 锯齿
        # "x": {
        #     "nodes": np.array([
        #         [-m, -d, 0],
        #         [-m, d, 0],
        #         [-m/2, -d, 0],
        #         [-m/2, d, 0],
        #         [-m/2, m-d/2, 0],
        #         [-m, m-d/2, 0],
        #         [-m, d, 0],
        #         [d, m/2-d/2, 0],
        #         [d, m-d/2, 0],  #8,y+d
        #         [-d, m/2-d/2, 0],
        #         [-d, -m+d/2, 0],  # 10 ,y-d
        #         [d, -m+d/2, 0],  # 11 ,y-d
        #         [d, -m/2+d/2, 0],
        #         [m, -m/2+d/2, 0],  # +d
        #         [m, -m+d/2, 0],  #14 +d,y-d
        #         [m/2, -m/2+d/2, 0],
        #         [m/2, d, 0],
        #         [m, -d, 0],  # 17+d
        #         [m-d, d, 0],
        #         [m, d, 0],
        #         [m, -d, 0],  # 20
        #         [-m/2, m/2-d/2, 0],
        #         [-d, m-d/2, 0],
        #         [-m, m/2-d/2, 0],
        #         [-d, -m/2+d/2, 0],
        #         [m/2, -d, 0],
        #         [-m+d, -d, 0],
        #     ]).astype(float),
        #     "elements": np.array([
        #         [4, 0, 1, 6, 26],
        #         [4, 26, 6, 3, 2],
        #         [4, 6, 23, 21, 3],
        #         [4, 23, 5, 22, 9],
        #         [4, 22, 8, 7, 9],
        #         [4, 7, 12, 24, 9],
        #         [4, 12, 11, 10, 24],
        #         [4, 13, 14, 11, 12],
        #         [4,25,17,13,15],
        #         [4,18,17,25,16],
        #         [4,19,20,17,18],
        #     ]),
        #     "cell_types": np.ones(11) * 9,
        # },
        "x": {
            "nodes": np.array([
                [-m+2*d, d/2, 0],
                [-m+2*d, -d/2, 0],
                [-d/2, -m+2*d, 0],
                [d/2, -m+2*d, 0],
                [m-2*d, -d/2, 0],
                [m-2*d, d/2, 0],
                [d/2, m-2*d, 0],
                [-d/2, m-2*d, 0],
                [-m, d, 0],
                [-m, -d, 0],
                [-d, -m, 0],
                [d, -m, 0],
                [m, -d, 0],
                [m, d, 0],
                [d, m, 0],
                [-d, m, 0],
            ]).astype(float),
            "elements": np.array([
                [4, 0, 8, 9, 1],
                [4, 1, 9, 10, 2],
                [4, 2, 10, 11, 3],
                [4, 3, 11, 12, 4],
                [4, 4, 12, 13, 5],
                [4, 5, 13, 14, 6],
                [4, 6, 14, 15, 7],
                [4, 7, 15, 8, 0],
            ]),
            "cell_types": np.ones(8) * 9,
        },
        "empty": {
            "nodes": np.array([
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
            ]).astype(float),
            "elements": np.array([
                [4, 0, 1, 2, 3],
            ]),
            "cell_types": np.ones(1) * 9,
        },
       
    }

    return block
