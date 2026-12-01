from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\experiments\run_all.py")
s = p.read_text(encoding="utf-8")
old = '''    ("report0", "write_report_phase0.py", ["reports/phase0_representation_audit.md"], []),
]'''
new = '''    ("phase1", "phase1_baselines.py", ["results/phase1/summary.csv"],
     ["--seeds", "0,1", "--device", "cuda"]),
    ("phase2", "phase2_preservation.py", ["results/phase2/structure_tradeoff.csv"],
     ["--seeds", "0", "--device", "cuda"]),
    ("phase3", "phase3_text_grounding.py", ["results/phase3/text_conditioned_localization.csv"],
     ["--folds", "0,1,2,3,4", "--device", "cuda"]),
    ("phase6", "phase6_retrieval.py", ["results/phase6/retrieval_summary.csv"],
     ["--folds", "0,1,2,3,4", "--device", "cuda"]),
    ("phase4", "phase4_joint_analysis.py", ["results/phase4/joint_correlations.csv"], []),
    ("report0", "write_report_phase0.py", ["reports/phase0_representation_audit.md"], []),
    ("figures", "make_figures.py", ["figures/Paper_Figures/Fig11_JointAnalysis.png"], []),
    ("reports", "write_reports.py", ["reports/Research_Conclusions.md"], []),
]'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("run_all updated")
