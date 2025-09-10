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
import pygmsh
from utils.remove_repeated_nodes import remove_repeated_nodes
from utils.create_rectangle_mesh import create_rectangle_mesh



def block_mesher(name="cross", d=1, m=6, n=0, num_elems_d=4, num_elems_m=10,amp_ratio_1=0.9, Nx=19, Ny=5,cycles=2,amp_ratio_2=0.4, nx_arm=8, ny_arm=8, n_center=5 ):
    """
    Generate the fem mesh with solid elements for the input 2d block.
    Inputs:
        d: One half thickness of the arm.
        m: Length of the arm.
        n: Offset of the center.
        num_elems_d: Number of elements in the d-direction.
        num_elems_m: Number of elements in the m-direction.
    """
    def process_raw_mesh(nodes_list, elements_list):
        """
        Remove repeated nodes and convert the mesh info to the Pyvista format.
        """
        all_nodes = np.vstack(nodes_list)
        all_elements = np.zeros(np.vstack(elements_list).shape)

        elem_count = 0
        node_count = 0
        for nodes, elements in zip(nodes_list, elements_list):
            elements += node_count
            all_elements[elem_count:elem_count+elements.shape[0]] = elements
            elem_count += elements.shape[0]
            node_count += nodes.shape[0]

        nodes, elements = remove_repeated_nodes(
            all_nodes, all_elements.astype(int), precision=12)
        nodes = np.hstack((nodes, np.zeros((nodes.shape[0], 1))))
        elements = np.hstack((np.ones((elements.shape[0], 1))*elements.shape[1],
                             elements)).astype(int)
        cell_types = np.ones(elements.shape[0], dtype=int) * 9
        return elements, cell_types, nodes

    def coord_transformation(r, s, vx, vy):
        """
        Compute coordinates in a rectangular field after tranformation.
        Inputs:
            r, s: Coordinates in the natural coordinate system.
            vx, vy: Coordinates of four vertexes of the transformed field.
        Outputs:
            coord_x, coord_y: Coordinates in the transformed field.
        """
        r_vec = np.array([-1, 1, 1, -1])
        s_vec = np.array([-1, -1, 1, 1])
        temp1 = r.reshape(-1, 1) * r_vec
        temp2 = s.reshape(-1, 1) * s_vec
        N = (1 + temp1) * (1 + temp2) / 4
        coord_x = np.sum(N * vx, axis=1)
        coord_y = np.sum(N * vy, axis=1)
        return coord_x, coord_y

    if name == "corner":
        nodes1, elements1 = create_rectangle_mesh(2, 2, num_elems_d, num_elems_m)
        nodes1 -= 1
        vx = np.array([-(m*n+d*(m+n))/m, d-n+d*n/m, d, -d])
        vy = np.array([-(m*n+d*(m+n))/m, d-n+d*n/m, m, m])
        nodes1[:, 0], nodes1[:, 1] = coord_transformation(
            nodes1[:, 0], nodes1[:, 1], vx, vy)
        nodes2, elements2 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes2 -= 1
        vx = np.array([-(m*n+d*(m+n))/m, m, m, d-n+d*n/m])
        vy = np.array([-(m*n+d*(m+n))/m, -d, d, d-n+d*n/m])
        nodes2[:, 0], nodes2[:, 1] = coord_transformation(
            nodes2[:, 0], nodes2[:, 1], vx, vy)
        elements, cell_types, nodes = process_raw_mesh(
            [nodes1, nodes2],
            [elements1, elements2])
    if name == "sine_corner":
        nodes1, elements1 = create_rectangle_mesh(2, 2, num_elems_d, num_elems_m)
        nodes1 -= 1
        vx = np.array([-(m*n+d*(m+n))/m, d-n+d*n/m, d, -d])
        vy = np.array([-(m*n+d*(m+n))/m, d-n+d*n/m, m, m])
        nodes1[:, 0], nodes1[:, 1] = coord_transformation(
            nodes1[:, 0], nodes1[:, 1], vx, vy)
        nodes2, elements2 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes2 -= 1
        vx = np.array([-(m*n+d*(m+n))/m, m, m, d-n+d*n/m])
        vy = np.array([-(m*n+d*(m+n))/m, -d, d, d-n+d*n/m])
        nodes2[:, 0], nodes2[:, 1] = coord_transformation(
            nodes2[:, 0], nodes2[:, 1], vx, vy)
        elements, cell_types, nodes = process_raw_mesh(
            [nodes1, nodes2],
            [elements1, elements2])
    elif name == "cross":
        nodes1, elements1 = create_rectangle_mesh(2*d, 2*d, num_elems_d, num_elems_d)  # Middle
        nodes1 -= d
        nodes2, elements2 = create_rectangle_mesh(m-d, 2*d, num_elems_m, num_elems_d)  # Left
        nodes2[:, 0] -= m
        nodes2[:, 1] -= d
        nodes3 = nodes2.copy()  # Right
        nodes3[:, 0] += m + d
        elements3 = elements2.copy()
        nodes4, elements4 = create_rectangle_mesh(2*d, m-d, num_elems_d, num_elems_m)  # Top
        nodes4[:, 0] -= d
        nodes4[:, 1] += d
        nodes5 = nodes4.copy()  # Bottom
        nodes5[:, 1] -= m + d
        elements5 = elements4.copy()
        elements, cell_types, nodes = process_raw_mesh(
            [nodes1, nodes2, nodes3, nodes4, nodes5],
            [elements1, elements2, elements3, elements4, elements5])


    elif name == "sine_cross":
        amp = amp_ratio_2 * d
        nodes_list = []
        elements_list = []

        def add_structured_strip(x_range, y_range, axis='x', reverse=False):
            """生成一段结构化 strip（可加正弦扰动）"""
            if axis == 'x':
                x = np.linspace(*x_range, nx_arm)
                y = np.linspace(*y_range, n_center if y_range[0] >= -d and y_range[1] <= d else ny_arm)
                X, Y = np.meshgrid(x, y)
                phase = np.pi * cycles * (X - x[0]) / (x[-1] - x[0])
                Y += amp * np.sin(phase)
            else:
                y = np.linspace(*y_range, ny_arm)
                x = np.linspace(*x_range, n_center if x_range[0] >= -d and x_range[1] <= d else nx_arm)
                X, Y = np.meshgrid(x, y)
                phase = np.pi * cycles * (Y - y[0]) / (y[-1] - y[0])
                X += amp * np.sin(phase)

            # 平整区域不扰动（中心块）
            if abs(x_range[0]) <= d and abs(x_range[1]) <= d and abs(y_range[0]) <= d and abs(y_range[1]) <= d:
                X, Y = np.meshgrid(np.linspace(*x_range, n_center), np.linspace(*y_range, n_center))

            # 当前 strip 的节点和单元
            nodes = np.stack([X.flatten(), Y.flatten()], axis=1)  # (N, 2)
            ny, nx = X.shape
            elems = []
            for j in range(ny - 1):
                for i in range(nx - 1):
                    n0 = j * nx + i
                    n1 = n0 + 1
                    n2 = n0 + nx + 1
                    n3 = n0 + nx
                    elems.append([n0, n1, n2, n3])
            elems = np.array(elems, dtype=int)

            nodes_list.append(nodes)
            elements_list.append(elems)

        # 中心块
        add_structured_strip(x_range=(-d, d), y_range=(-d, d), axis='x')

        # 左臂
        add_structured_strip(x_range=(-m, -d), y_range=(-d, d), axis='x')
        # 右臂
        add_structured_strip(x_range=(d, m), y_range=(-d, d), axis='x')
        # 上臂
        add_structured_strip(x_range=(-d, d), y_range=(d, m), axis='y')
        # 下臂
        add_structured_strip(x_range=(-d, d), y_range=(-m, -d), axis='y')

        # 后处理：去重 & 转 PyVista 格式
        elements, cell_types, nodes = process_raw_mesh(nodes_list, elements_list)




    # elif name == "sine_cross":
    #     amp = amp_ratio_2 * d
    #     nodes = []
    #     elements = []
    #
    #     def add_structured_strip(x_range, y_range, axis='x', reverse=False):
    #         """生成一段结构化 strip（可加正弦扰动）"""
    #         if axis == 'x':
    #             x = np.linspace(*x_range, nx_arm)
    #             y = np.linspace(*y_range, n_center if y_range[0] >= -d and y_range[1] <= d else ny_arm)
    #             X, Y = np.meshgrid(x, y)
    #             phase = np.pi * cycles * (X - x[0]) / (x[-1] - x[0])
    #             Y += amp * np.sin(phase)
    #         else:
    #             y = np.linspace(*y_range, ny_arm)
    #             x = np.linspace(*x_range, n_center if x_range[0] >= -d and x_range[1] <= d else nx_arm)
    #             X, Y = np.meshgrid(x, y)
    #             phase = np.pi * cycles * (Y - y[0]) / (y[-1] - y[0])
    #             X += amp * np.sin(phase)
    #
    #         # 平整区域不扰动
    #         if abs(x_range[0]) <= d and abs(x_range[1]) <= d and abs(y_range[0]) <= d and abs(y_range[1]) <= d:
    #             X, Y = np.meshgrid(np.linspace(*x_range, n_center), np.linspace(*y_range, n_center))
    #
    #         base = len(nodes)
    #         nodes.extend(np.stack([X.flatten(), Y.flatten(), np.zeros_like(X).flatten()], axis=1).tolist())
    #
    #         ny, nx = X.shape
    #         for j in range(ny - 1):
    #             for i in range(nx - 1):
    #                 n0 = base + j * nx + i
    #                 n1 = n0 + 1
    #                 n2 = n0 + nx + 1
    #                 n3 = n0 + nx
    #                 elements.append([4, n0, n1, n2, n3])
    #
    #     # 中心块（无扰动）
    #     add_structured_strip(x_range=(-d, d), y_range=(-d, d), axis='x')
    #
    #     # 左臂
    #     add_structured_strip(x_range=(-m, -d), y_range=(-d, d), axis='x')
    #     # 右臂
    #     add_structured_strip(x_range=(d, m), y_range=(-d, d), axis='x')
    #     # 上臂
    #     add_structured_strip(x_range=(-d, d), y_range=(d, m), axis='y')
    #     # 下臂
    #     add_structured_strip(x_range=(-d, d), y_range=(-m, -d), axis='y')
    #
    #     nodes = np.array(nodes)
    #     elements = np.array(elements, dtype=int)
    #     cell_types = np.ones(len(elements)) * 9  # VTK_QUAD

    elif name == "line":
        amp = d * amp_ratio_1
        s = np.linspace(0, 1, Nx)
        t = np.linspace(0, 1, Ny)

        # Compute x-coordinates
        X = (-m + 2 * m * s)[:, None] * np.ones(Ny)[None, :]  # (Nx, Ny)

        # Compute theta(s)
        Theta = np.pi * cycles * (2 * s - 1)

        # Compute y_bottom and y_top
        Y_bot = -d + amp * np.sin(Theta)
        Y_top = d + amp * np.sin(Theta)

        # Compute y-coordinates for each (i,j)
        Y = Y_bot[:, None] + t[None, :] * (Y_top[:, None] - Y_bot[:, None])  # Shape: (Nx, Ny)

        # z-coordinates are all zero (2D geometry)
        Z = np.zeros_like(Y)

        # Flatten nodes into a list
        nodes = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1).astype(float)

        # Generate quadrilateral elements
        elements = []
        for i in range(Nx - 1):
            for j in range(Ny - 1):
                a = i * Ny + j
                b = (i + 1) * Ny + j
                c = (i + 1) * Ny + (j + 1)
                d_ = i * Ny + (j + 1)
                elements.append([4, a, b, c, d_])
        elements = np.array(elements)

        # Cell types: all are VTK_QUAD (9)
        cell_types = np.ones(len(elements), dtype=int) * 9
    # elif name == "line":
    #     nx = num_elems_m * 2 + num_elems_d  # 与原 line 一致的横向网格数
    #     ny = num_elems_d  # 高度方向分为上下 ny 条
    #
    #     amp = d * 0.3
    #     cycles = 2
    #
    #     # 横向节点分布（等距）
    #     x = np.linspace(-m, m, nx + 1)
    #     # y 的采样是 [-d, d] 等间距分布
    #     y_base = np.linspace(-d, d, ny + 1)
    #
    #     # 构造 nodes
    #     nodes = []
    #     for j in range(ny + 1):  # y方向行数
    #         decay = np.sin(np.pi * j / ny)
    #         for i in range(nx + 1):  # x方向列数
    #             xi = x[i]
    #             yi = y_base[j]
    #             # 添加正弦扰动，仅在上下边界层影响
    #             if j == 0:
    #                 yi += 3 * amp * np.sin(2 * np.pi * cycles * xi / (2 * m))  # bottom
    #             elif j == ny:
    #                 yi += 3 * amp * np.sin(2 * np.pi * cycles * xi / (2 * m))  # top
    #             nodes.append([xi, yi, 0.0])
    #     nodes = np.array(nodes)
    #
    #     # 构造四边形单元元素
    #     elements = []
    #     for j in range(ny):
    #         for i in range(nx):
    #             n0 = j * (nx + 1) + i
    #             n1 = n0 + 1
    #             n2 = n0 + (nx + 1)
    #             n3 = n2 + 1
    #             elements.append([4, n0, n1, n3, n2])
    #     elements = np.array(elements)
    #
    #     cell_types = np.ones(len(elements)) * 9  # VTK_QUAD

    elif name == "skew":
        nodes1, elements1 = create_rectangle_mesh(2*d, 2*d, num_elems_d, num_elems_d)  # Middle
        nodes1 -= d
        nodes2, elements2 = create_rectangle_mesh(m-d, 2*d, num_elems_m, num_elems_d)  # Left
        nodes2[:, 0] -= m
        nodes2[:, 1] -= d
        nodes3 = nodes2.copy()  # Right
        nodes3[:, 0] += m + d
        elements3 = elements2.copy()
        elements, cell_types, nodes = process_raw_mesh(
            [nodes1, nodes2, nodes3],
            [elements1, elements2, elements3])
    # elif name == "skew":
    #     nodes1, elements1 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
    #     nodes1 -= 1
    #     vx = np.array([-d, m, m, d])
    #     vy = np.array([m, -d, d, m])
    #     nodes1[:, 0], nodes1[:, 1] = coord_transformation(
    #         nodes1[:, 0], nodes1[:, 1], vx, vy)
    #     elements, cell_types, nodes = process_raw_mesh([nodes1], [elements1])
    elif name == "t":
        nodes1, elements1 = create_rectangle_mesh(2*d, 2*d, num_elems_d, num_elems_d)
        nodes1 -= d
        nodes1[:, 1] += n
        nodes2, elements2 = create_rectangle_mesh(2*d, m-d+n, num_elems_d, num_elems_m)
        nodes2[:, 0] -= d
        nodes2[:, 1] -= m
        nodes3, elements3 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes3 -= 1
        vx = np.array([-m, -d, -d, -m])
        vy = np.array([-d, -d+n, d+n, d])
        nodes3[:, 0], nodes3[:, 1] = coord_transformation(
            nodes3[:, 0], nodes3[:, 1], vx, vy)
        nodes4, elements4 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes4 -= 1
        vx = np.array([d, m, m, d])
        vy = np.array([-d+n, -d, d, d+n])
        nodes4[:, 0], nodes4[:, 1] = coord_transformation(
            nodes4[:, 0], nodes4[:, 1], vx, vy)
        elements, cell_types, nodes = process_raw_mesh(
            [nodes1, nodes2, nodes3, nodes4],
            [elements1, elements2, elements3, elements4])
    elif name == "sine_t":
        # 与 sine_cross 一致的外部参数/风格：
        # d, m, n, cycles, amp_ratio_2, nx_arm, ny_arm, n_center 由外部统一传入
        amp = amp_ratio_2 * d
        nodes = []
        elements = []

        def add_structured_strip(x_range, y_range, axis='x', shift=(0.0, 0.0)):
            """
            生成一段结构化 strip（可加正弦扰动 + 线性偏移，用于 T 的横臂）
            - axis='x': 沿 x 展开，y 起伏（横臂）
            - axis='y': 沿 y 展开，x 起伏（竖臂）
            - shift: 仅对 axis='x' 生效，表示沿 x 从起点到终点的线性 y 偏移 (start, end)
            """
            if axis == 'x':
                x = np.linspace(*x_range, nx_arm)
                # 横向 strip 的厚向与中心走廊对齐：y ∈ [-d, d] 用 n_center，否则用 ny_arm
                use_ny = n_center if (y_range[0] >= -d and y_range[1] <= d) else ny_arm
                y = np.linspace(*y_range, use_ny)
                X, Y = np.meshgrid(x, y)

                # 正弦扰动（沿 x），再叠加线性 y 偏移
                phase = np.pi * cycles * (X - x[0]) / (x[-1] - x[0]) if x[-1] != x[0] else 0.0
                y_shift = np.linspace(shift[0], shift[1], X.shape[1])[None, :]  # 1×nx，按列广播
                Y = Y + amp * np.sin(phase) + y_shift

            else:  # axis == 'y'
                y = np.linspace(*y_range, ny_arm)
                # 竖臂在中心走廊范围内的横向网格与中心一致
                use_nx = n_center if (x_range[0] >= -d and x_range[1] <= d) else nx_arm
                x = np.linspace(*x_range, use_nx)
                X, Y = np.meshgrid(x, y)

                # 正弦扰动（沿 y），竖臂不做 y 偏移
                phase = np.pi * cycles * (Y - y[0]) / (y[-1] - y[0]) if y[-1] != y[0] else 0.0
                X = X + amp * np.sin(phase)

            # —— 中心矩形保持平整（无扰动、无偏移）——
            if (x_range[0] >= -d and x_range[1] <= d and
                    y_range[0] >= -d + n and y_range[1] <= d + n):
                X, Y = np.meshgrid(np.linspace(*x_range, n_center),
                                   np.linspace(*y_range, n_center))

            # 写入节点
            base = len(nodes)
            nodes.extend(np.stack([X.ravel(), Y.ravel(), np.zeros_like(X).ravel()], axis=1).tolist())

            # 生成四边形单元（与 sine_cross 相同顺序）
            ny, nx = X.shape
            for j in range(ny - 1):
                for i in range(nx - 1):
                    n0 = base + j * nx + i
                    n1 = n0 + 1
                    n2 = n0 + nx + 1
                    n3 = n0 + nx
                    elements.append([4, n0, n1, n2, n3])

        # === 1) 中心矩形：整体上移 n，保持平整 ===
        add_structured_strip(x_range=(-d, d), y_range=(-d + n, d + n), axis='x', shift=(0.0, 0.0))

        # === 2) 横杆左臂：x ∈ [-m, -d]，靠近中心处需要上移至 n，远端回到 0 ===
        #      因此沿 x 的线性 y 偏移设置为 0 → n
        add_structured_strip(x_range=(-m, -d), y_range=(-d, d), axis='x', shift=(0.0, n))

        # === 3) 横杆右臂：x ∈ [d, m]，靠中心处为 n，远端回到 0 ===
        #      因此沿 x 的线性 y 偏移设置为 n → 0
        add_structured_strip(x_range=(d, m), y_range=(-d, d), axis='x', shift=(n, 0.0))

        # === 4) 竖直臂（立柱）：仅在下方，y ∈ [-m, -d + n]，与中心矩形下边对齐 ===
        add_structured_strip(x_range=(-d, d), y_range=(-m, -d + n), axis='y')

        nodes = np.array(nodes)
        elements = np.array(elements, dtype=int)
        cell_types = np.ones(len(elements), dtype=int) * 9  # VTK_QUAD

    elif name == "v":
        nodes1, elements1 = create_rectangle_mesh(2*d, 2*d, num_elems_d, num_elems_d)
        nodes1[:, 0] -= d
        nodes1[:, -1] -= m
        nodes2, elements2 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes2 -= 1
        vx = np.array([-m, -d, -d, -m])
        vy = np.array([-d, -m, -m+2*d, d])
        nodes2[:, 0], nodes2[:, 1] = coord_transformation(
            nodes2[:, 0], nodes2[:, 1], vx, vy)
        nodes3, elements3 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes3 -= 1
        vx = np.array([d, m, m, d])
        vy = np.array([-m, -d, d, -m+2*d])
        nodes3[:, 0], nodes3[:, 1] = coord_transformation(
            nodes3[:, 0], nodes3[:, 1], vx, vy)
        elements, cell_types, nodes = process_raw_mesh(
            [nodes1, nodes2, nodes3],
            [elements1, elements2, elements3])
    elif name == "x":
        nodes1, elements1 = create_rectangle_mesh(2, 2, num_elems_d, num_elems_d)
        nodes1 -= 1
        vx = np.array([-m, -m+2*d, -m+2*d, -m])
        vy = np.array([-d, -d/2, d/2, d])
        nodes1[:, 0], nodes1[:, 1] = coord_transformation(
            nodes1[:, 0], nodes1[:, 1], vx, vy)
        nodes2, elements2 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes2 -= 1
        vx = np.array([-m, -d, -d/2, -m+2*d])
        vy = np.array([-d, -m, -m+2*d, -d/2])
        nodes2[:, 0], nodes2[:, 1] = coord_transformation(
            nodes2[:, 0], nodes2[:, 1], vx, vy)
        nodes3, elements3 = create_rectangle_mesh(2, 2, num_elems_d, num_elems_d)
        nodes3 -= 1
        vx = np.array([-d, d, d/2, -d/2])
        vy = np.array([-m, -m, -m+2*d, -m+2*d])
        nodes3[:, 0], nodes3[:, 1] = coord_transformation(
            nodes3[:, 0], nodes3[:, 1], vx, vy)
        nodes4, elements4 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes4 -= 1
        vx = np.array([d, m, m-2*d, d/2])
        vy = np.array([-m, -d, -d/2, -m+2*d])
        nodes4[:, 0], nodes4[:, 1] = coord_transformation(
            nodes4[:, 0], nodes4[:, 1], vx, vy)
        nodes5, elements5 = create_rectangle_mesh(2, 2, num_elems_d, num_elems_d)
        nodes5 -= 1
        vx = np.array([m-2*d, m, m, m-2*d])
        vy = np.array([-d/2, -d, d, d/2])
        nodes5[:, 0], nodes5[:, 1] = coord_transformation(
            nodes5[:, 0], nodes5[:, 1], vx, vy)
        nodes6, elements6 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes6 -= 1
        vx = np.array([d/2, m-2*d, m, d])
        vy = np.array([m-2*d, d/2, d, m])
        nodes6[:, 0], nodes6[:, 1] = coord_transformation(
            nodes6[:, 0], nodes6[:, 1], vx, vy)
        nodes7, elements7 = create_rectangle_mesh(2, 2, num_elems_d, num_elems_d)
        nodes7 -= 1
        vx = np.array([-d/2, d/2, d, -d])
        vy = np.array([m-2*d, m-2*d, m, m])
        nodes7[:, 0], nodes7[:, 1] = coord_transformation(
            nodes7[:, 0], nodes7[:, 1], vx, vy)
        nodes8, elements8 = create_rectangle_mesh(2, 2, num_elems_m, num_elems_d)
        nodes8 -= 1
        vx = np.array([-m+2*d, -d/2, -d, -m])
        vy = np.array([d/2, m-2*d, m, d])
        nodes8[:, 0], nodes8[:, 1] = coord_transformation(
            nodes8[:, 0], nodes8[:, 1], vx, vy)
        elements, cell_types, nodes = process_raw_mesh(
            [nodes1, nodes2, nodes3, nodes4, nodes5, nodes6, nodes7, nodes8],
            [elements1, elements2, elements3, elements4, elements5, elements6, elements7, elements8])


    return elements, cell_types, nodes

