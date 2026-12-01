CPU准备检查第1次，尚未冻结、未执行GPU：

code/queue.py名称遮蔽Python标准库queue，torch导入Queue时报ImportError。
进程退出1，无模型前向、无优化、无生成。修正为code/launch_gate.py，保留此记录。
原B训练未修改或重启。
