from pathlib import Path
import re,subprocess
R=Path(__file__).resolve().parent;Q=R/'qa';Q.mkdir(exist_ok=True)
page=(R/'comparison_report.html').read_text(encoding='utf-8');script=re.search(r'<script>([\s\S]*)</script>',page).group(1);(Q/'comparison_script.js').write_text(script,encoding='utf-8');subprocess.run(['node','--check',str(Q/'comparison_script.js')],check=True,capture_output=True)
checks='''<script>function check(x,m){if(!x)throw new Error(m)}check($('historyCase').options.length===354,'historical cases');check($('historyGrid').querySelectorAll('canvas').length===10,'historical schemes');check($('searchCase').options.length===16,'search cases');check($('activationCase').options.length===24,'activation cases');check($('relationCase').options.length===96,'relation cases');$('historyCase').value='1';$('historyCase').dispatchEvent(new Event('change'));$('top5').checked=true;$('top5').dispatchEvent(new Event('change'));$('evidenceProject').selectedIndex=5;$('evidenceProject').dispatchEvent(new Event('change'));check($('evidenceTable').querySelectorAll('tr').length>=3,'Evidence variants');$('activationCase').value='1';$('activationCase').dispatchEvent(new Event('change'));$('relationCase').value='2';$('relationCase').dispatchEvent(new Event('change'));$('historyCase').value='0';$('historyCase').dispatchEvent(new Event('change'));document.documentElement.setAttribute('data-qa','passed');</script>'''
test=page.replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="../">').replace('</main></html>',checks+'</main></html>');(Q/'comparison_test.html').write_text(test,encoding='utf-8')
args=['C:/Program Files/Google/Chrome/Application/chrome.exe','--headless','--disable-gpu','--no-sandbox','--disable-breakpad','--disable-crash-reporter','--disable-features=Crashpad','--no-first-run','--no-default-browser-check','--allow-file-access-from-files','--user-data-dir='+str(Q/'chrome-profile'),'--window-size=1500,1500','--virtual-time-budget=3500','--screenshot='+str(Q/'comparison.png'),'--dump-dom',(Q/'comparison_test.html').as_uri()]
r=subprocess.run(args,capture_output=True,timeout=50)
try:dom=r.stdout.decode('utf-8')
except UnicodeDecodeError:dom=r.stdout.decode('gb18030',errors='replace')
(Q/'rendered.html').write_text(dom,encoding='utf-8');(Q/'stderr.txt').write_bytes(r.stderr)
assert 'data-qa="passed"' in dom and 'data-report-ready="true"' in dom
assert len(re.findall('<canvas ',re.sub(r'<script>[\s\S]*?</script>','',dom)))==16
print('Verified report scripts, 354-case/10-method viewer, Evidence selector, Top-5 toggle, 24 activation cases, 96 relation cases, 16 search cases.')
