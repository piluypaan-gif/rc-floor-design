# main.py
# 水工钢筋混凝土单向板肋形楼盖辅助程序

from input_data import project_data, load_data, material_data, factor_data
from checks import check_basic_data


def print_title():
    print("=" * 50)
    print("水工钢筋混凝土单向板肋形楼盖辅助程序")
    print("阶段 1：基本参数输入与检查")
    print("=" * 50)


def print_data(title, data):
    print(f"\n【{title}】")
    for key, value in data.items():
        print(f"{key}: {value}")


def main():
    print_title()

    print_data("结构基本参数", project_data)
    print_data("荷载参数", load_data)
    print_data("材料参数", material_data)
    print_data("安全系数与分项系数", factor_data)

    print("\n正在检查基础参数...")
    ok = check_basic_data(project_data, load_data, material_data, factor_data)

    if ok:
        print("检查结果：基础参数暂未发现明显错误。")
    else:
        print("检查结果：存在错误，请修改 input_data.py 中的参数。")


if __name__ == "__main__":
    main()