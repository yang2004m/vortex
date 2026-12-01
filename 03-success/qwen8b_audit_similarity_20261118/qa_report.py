import re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
page=(ROOT/'report.html').read_text(encoding='utf-8')
qa=ROOT/'qa';qa.mkdir(exist_ok=True)
script=re.search(r'<script>([\s\S]*)</script>',page).group(1)
(qa/'report_script.js').write_text(script,encoding='utf-8')
subprocess.run(['node','--check',str(qa/'report_script.js')],check=True,capture_output=True)
checks='''<script>
function check(x,m){if(!x)throw new Error(m)}
check(document.querySelectorAll('article').length===30,'initial cards');
$('kind').value='patch';$('kind').dispatchEvent(new Event('input'));check($('count').textContent.startsWith('1260'),'patch filter');
$('search').value=rows.find(r=>r.kind==='patch').id;$('search').dispatchEvent(new Event('input'));check(document.querySelectorAll('article').length===1,'search');
$('search').value='';$('search').dispatchEvent(new Event('input'));$('next').click();check($('count').textContent.includes('2/'),'pagination');
$('kind').value='';$('kind').dispatchEvent(new Event('input'));$('sort').value='high';$('sort').dispatchEvent(new Event('input'));check(document.querySelector('.score').textContent===Math.max(...rows.map(r=>r.cosine_description)).toFixed(4),'sorting');
$('sort').value='low';$('sort').dispatchEvent(new Event('input'));document.documentElement.setAttribute('data-qa','passed');
</script>'''
test_page=page.replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="../">').replace('</main></html>',checks+'</main></html>')
(qa/'report_test.html').write_text(test_page,encoding='utf-8')
chrome='C:/Program Files/Google/Chrome/Application/chrome.exe'
args=[chrome,'--headless','--disable-gpu','--no-sandbox','--disable-breakpad','--disable-crash-reporter','--disable-features=Crashpad','--no-first-run','--no-default-browser-check','--allow-file-access-from-files','--user-data-dir='+str(qa/'chrome-profile'),'--window-size=1500,1500','--virtual-time-budget=3000','--screenshot='+str(qa/'report.png'),'--dump-dom',(qa/'report_test.html').as_uri()]
r=subprocess.run(args,capture_output=True,timeout=50)
try:dom=r.stdout.decode('utf-8')
except UnicodeDecodeError:dom=r.stdout.decode('gb18030',errors='replace')
(qa/'rendered.html').write_text(dom,encoding='utf-8')
(qa/'chrome_stderr.txt').write_bytes(r.stderr)
assert len(re.findall(r'<article>',re.sub(r'<script>[\s\S]*?</script>','',dom)))==30,dom[-1500:]
assert '2320 项' in dom
assert 'data-qa="passed"' in dom
assert (qa/'report.png').is_file()
print('Verified JavaScript syntax, 30 rendered cards, 2320 total items, filtering, search, pagination, sorting; screenshot saved.')
