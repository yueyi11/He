# scripts/virtual_growth_script.py
import numpy as np
from virtual_growth.main import main


# 移除全局dim定义，改为通过函数参数传入
def virtual_growth_script(dim=2, loop_num=0, frequency_hints=None):
    match dim:
        case 2:
            mesh_size = (1, 1)
            element_size = (8, 8)
            candidates = ["sine_cross", "sine_t", "line", "corner"]
            num_elems = np.prod(mesh_size)
            # 使用外部传入的固定频率，不再内部生成
            if frequency_hints is None:
                # 保留默认生成逻辑（兼容旧调用）
                frequency_hints = np.random.rand(num_elems, len(candidates))
                frequency_hints = frequency_hints / np.sum(frequency_hints, axis=1).reshape(-1, 1)
            d, m, n = 0.20, 0.75, 0.25
            data_path = "virtual_growth_data/2d/"
            # 保存路径加入loop_num，避免覆盖
            save_path = f"designs/2d/loop_{loop_num}/"
            # 文件名加入loop_num
            fig_name = f"symbolic_graph_{loop_num}.jpg"
            gif_name = f"symbolic_graph_{loop_num}.gif"
            # 符号网格保存名加入loop_num
            save_mesh_name = f"symbolic_graph_{loop_num}.npy"
        case 3:
            # 3D逻辑（略，保持原有）
            mesh_size = (1, 1, 1)
            element_size = (3, 3, 3)
            candidates = ["cross", "t", "corner","line"]
            num_elems = np.prod(mesh_size)
            frequency_hints = np.random.rand(num_elems, len(candidates)) if frequency_hints is None else frequency_hints
            frequency_hints = frequency_hints / np.sum(frequency_hints, axis=1).reshape(-1, 1)
            d, m, n = 0.2, 1.0, 0.0
            data_path = "virtual_growth_data/3d/"
            save_path = f"designs/3d/loop_{loop_num}/"
            fig_name = f"symbolic_graph_{loop_num}.jpg"
            gif_name = f"symbolic_graph_{loop_num}.gif"
            save_mesh_name = f"symbolic_graph_{loop_num}.npy"

    # 调用main函数时传入带loop_num的参数
    main(
        mesh_size, element_size, candidates, frequency_hints,
        d, m, n, num_tries=10, print_frequency=True, make_figure=True,
        make_gif=True, data_path=data_path, save_path=save_path,
        fig_name=fig_name, gif_name=gif_name, save_mesh=True,
        save_mesh_path=save_path, save_mesh_name=save_mesh_name,  # 保存带编号的网格
        periodic=True
    )


# 保留原有run函数（假设run用于后续处理，需使用loop_num对应的路径）
def run(loop_num):
    dim = 2
    save_path = f"designs/{dim}d/loop_{loop_num}/"
    # 这里根据实际run函数的逻辑修改，例如读取save_path下的文件
    print(f"Running post-processing for loop {loop_num} in {save_path}")


if __name__ == "__main__":
    # 保留独立运行能力（默认生成频率）
    virtual_growth_script(dim=2)