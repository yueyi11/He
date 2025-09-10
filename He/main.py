import numpy as np
import os
from scripts.generate_mesh_script import generate_mesh_script
from scripts.generate_rules_script import generate_rules_script
from scripts.homogenize_script import homogenize_script
from scripts.virtual_growth_script import virtual_growth_script, run

if __name__ == "__main__":
    print("in top main", __name__)
    dim = 2
    total_loops = 100  # 改为重复运行5次
    # --------------------------
    # 生成固定的频率分布（仅一次，所有循环共用）
    # --------------------------
    # 与virtual_growth_script中dim=2的参数保持一致
    mesh_size = (1, 1)  # 来自virtual_growth_script的2D设置
    candidates = ["sine_cross", "sine_t", "line", "corner"]  # 来自virtual_growth_script的2D候选块
    num_elems = np.prod(mesh_size)  # 计算单元数量
    # 生成固定频率（所有循环共用这组频率）
    # fixed_frequency_hints = np.random.rand(num_elems, len(candidates))
    fixed_frequency_hints = np.array([
        [0.259497565,0.22729502988445502,0.32225526717140746,0.19095213803797656	]
 # 你的频率数组
    ])
 #    fixed_frequency_hints = fixed_frequency_hints / np.sum(fixed_frequency_hints, axis=1).reshape(-1, 1)
    output_dir = r"F:\jiayingqi\代码\备份\He\keps_results"  # 你可以改成你想要的目录
    os.makedirs(output_dir, exist_ok=True)
    freq_file_path = os.path.join(output_dir, "fixed_frequency_hints.txt")
    np.savetxt(freq_file_path, fixed_frequency_hints, fmt="%.6f")
    print(f" 固定频率已保存到: {freq_file_path}")

    # --------------------------
    # 循环运行5次（使用固定频率）
    # --------------------------
    for loop_num in range(total_loops):
        print(f"\n===== 开始第 {loop_num + 1}/{total_loops} 次循环 =====")

        # 1. 生成规则（如果规则固定，可移到循环外提高效率）
        generate_rules_script(dim=dim)

        # 2. 虚拟生长（传入固定频率，并用loop_num隔离文件）
        virtual_growth_script(
            dim=dim,
            loop_num=loop_num,
            frequency_hints=fixed_frequency_hints  # 传递固定频率
        )
        run(loop_num)  # 确保run函数也使用对应loop_num的路径

        # 3. 生成网格（读取对应loop_num的虚拟生长结果）
        generate_mesh_script(dim=dim, loop_num=loop_num)

        # 4. 均质化计算（读取对应loop_num的网格，保存结果到对应路径）
        homogenize_script(dim=dim, loop_num=loop_num)


        print(f"Completed loop {loop_num + 1}/{total_loops}")