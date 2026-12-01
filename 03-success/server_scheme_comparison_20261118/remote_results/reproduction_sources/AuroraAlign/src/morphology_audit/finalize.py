"""Run deterministic export, audit and packaging after all inference attempts finish."""
import sys
from pathlib import Path
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
def main():
 import export,compatibility,report,confusion_gallery,review_page,validate_release,package_release
 for phase in ['pilot','batch']:
  for module in [export,compatibility,report]:
   sys.argv=[module.__file__,'--phase',phase];module.main()
 for module in [confusion_gallery,review_page,validate_release,package_release]:
  sys.argv=[module.__file__];module.main()
if __name__=='__main__':main()
