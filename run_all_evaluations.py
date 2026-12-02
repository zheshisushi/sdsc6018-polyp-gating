"""Evaluate the 15 fixed checkpoints; verify against saved per-image results."""
import argparse,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--test-root',type=Path,required=True);p.add_argument('--weights-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parent;a.output.mkdir(parents=True,exist_ok=False)
subprocess.run([sys.executable,str(root/'verify_weights.py'),'--weights-root',str(a.weights_root)],check=True)
for v in ['A','B','C','B2','C2']:
 for s in [6018,6019,6020]:
  tag=f'{v}_seed{s}';dest=a.output/tag
  subprocess.run([sys.executable,str(root/'evaluate.py'),'--variant',v,'--checkpoint',str(a.weights_root/(tag+'.pth')),'--test-root',str(a.test_root),'--output',str(dest)],check=True)
  subprocess.run([sys.executable,str(root/'check_predictions.py'),'--actual',str(dest/'per_image.json'),'--reference',str(root/'evidence/test_scores'/(tag+'.json'))],check=True)
