"""Navigation, visual system, landing page and benchmark comparisons."""
import streamlit as st
import pandas as pd

PAGES = [
    ("Overview", "space_dashboard", "Workspace"),
    ("Testing lab", "biotech", ""),
    ("Model results", "bar_chart", ""),
    ("Review queue", "format_list_numbered", "Experiments"),
    ("Time replay", "timeline", ""),
    ("Robustness", "shield", ""),
    ("Quality checks", "fact_check", "Project"),
    ("Methodology", "menu_book", "")]

STYLE = """<style>
:root{--ink:#172341;--slate:#596783;--line:#dfe5ef;--blue:#334fd1;--teal:#037a69}
.stApp{background:#f5f7fb;color:var(--ink)}
[data-testid=stHeader]{background:transparent;height:2.4rem}
[data-testid=stMainBlockContainer]{padding:2.3rem 3.15rem 2.6rem;max-width:1460px}
[data-testid=stSidebar]{background:white;border-right:1px solid var(--line)}
[data-testid=stSidebarUserContent]{padding:0 1.25rem 1rem}
[data-testid=stSidebarHeader]{height:2.3rem}
[data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:.22rem}
[data-testid=stSidebar] button[kind]{justify-content:flex-start;border:0;border-radius:9px;padding:.6rem .85rem;box-shadow:none;min-height:42px}
[data-testid=stSidebar] button[kind=secondary]{background:transparent;color:#465473}
[data-testid=stSidebar] button[kind=primary]{background:#ecf0ff;color:#2e46c2;font-weight:700}
[data-testid=stSidebar] button[kind]:hover{background:#f0f4ff;color:var(--blue)}
[data-testid=stSidebar] button p{font-size:.92rem;font-weight:550}
.brand{display:flex;align-items:center;gap:10px;font-size:25px;font-weight:780;letter-spacing:-1.1px;padding:.2rem .65rem .9rem;color:var(--ink)}
.brand em{font-style:normal;color:var(--blue)}
.mark{width:35px;height:39px;clip-path:polygon(50% 0,96% 17%,90% 65%,74% 85%,50% 100%,26% 85%,10% 65%,4% 17%);background:linear-gradient(140deg,#5970fd,#2c41bd);display:grid;place-items:center}
.mark:before{content:'';width:14px;height:8px;border:3px solid white;border-top:0;border-right:0;transform:rotate(-45deg);margin-bottom:4px}
.group,.kicker{font-size:.68rem;font-weight:730;letter-spacing:1.6px;text-transform:uppercase;color:#77849e}
.group{padding:1.2rem .82rem .48rem}
.small,.muted{color:var(--slate);font-size:13px;line-height:1.55}
.statusbox{border-top:1px solid var(--line);margin:1.55rem .7rem 0;padding-top:1.2rem;color:var(--ink);font-size:13px}
.light{display:inline-block;border-radius:50%;height:8px;width:8px;background:#11a282;box-shadow:0 0 0 4px #e6f8f2;margin:0 10px 1px 3px}
.crumb{display:flex;justify-content:space-between;align-items:center;gap:15px;font-size:13px;color:var(--slate);padding:0 1px 5px}.crumb b{color:#27334f}.crumb span:last-child{font-size:12px}
h1,h2,h3{letter-spacing:-.035em;color:var(--ink)}h1{font-size:2.05rem}h3{font-size:1.17rem}
.st-key-hero{border-radius:21px;padding:35px 38px 34px;position:relative;overflow:hidden;background:radial-gradient(ellipse at 96% 105%,#274e91 0,transparent 48%),linear-gradient(112deg,#111e44 0%,#172b63 70%,#203878 100%);color:white}
.st-key-hero .kicker{color:#83ebd4;letter-spacing:1.8px;margin-bottom:14px}
.hero-title{font-size:clamp(34px,3.5vw,54px);line-height:1.06;letter-spacing:-.045em;font-weight:750;color:white;max-width:62%;margin-bottom:14px}
.hero-copy{color:#d1ddfa;font-size:15px;line-height:1.5;max-width:57%;padding-bottom:6px}
.st-key-hero button[kind=primary]{background:#f8fbff;color:#192e61;border:1px solid white;font-weight:650}
.st-key-hero button[kind=secondary]{color:#f8fbff;background:#ffffff0c;border:1px solid #ffffff65}
.st-key-hero button:hover{background:#c5f8ec!important;color:#152c50!important}
.st-key-hero button p{font-size:14px;font-weight:600}
.hero-art{position:absolute;right:1%;top:7%;width:37%;height:230px;pointer-events:none}
.orbit{position:absolute;left:0;top:-16%;width:104%;aspect-ratio:1;border-radius:50%;border:1px solid #96beff44;box-shadow:0 0 0 32px #8db5fa10,0 0 0 70px #8db5fa0c,0 0 0 110px #8db5fa07}
.plastic{position:absolute;width:85%;aspect-ratio:1.63;top:22%;right:4%;transform:rotate(-12deg);border:1px solid #bdcaff96;border-radius:17px;box-shadow:0 25px 40px #06173e70;background:radial-gradient(ellipse at 100% 0,#94eadb 0,transparent 56%),linear-gradient(135deg,#788cff,#4155be 85%);overflow:hidden}
.plastic:before,.plastic:after{content:'';position:absolute;border:1px solid #ffffff60;border-radius:50%;width:125%;height:165%;left:14%;top:5%;transform:rotate(28deg);box-shadow:0 0 0 8px #fff1,0 0 0 18px #fff1,0 0 0 31px #fff1}
.plastic:after{left:47%;top:15%}
.chip{position:absolute;top:30%;left:10%;height:18%;width:14%;border-radius:5px;background:linear-gradient(90deg,transparent 28%,#a593697a 29% 31%,transparent 32% 68%,#a593697a 69% 71%,transparent 72%),linear-gradient(#ffe0a7 46%,#c8a466 48% 52%,#ffe9bc 54%)}
.digits{position:absolute;left:10%;bottom:20%;font-size:clamp(11px,1.24vw,17px);letter-spacing:2px;font-weight:bold;color:#fff}
.pass{position:absolute;bottom:1%;right:0;background:#f2fffa;color:#086857;padding:10px 17px;border-radius:12px;box-shadow:0 10px 24px #071a4255;font-size:14px;font-weight:700;letter-spacing:.1px}
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:4px 0 6px}
.tile,[data-testid=stMetric]{background:white;border:1px solid var(--line);border-radius:14px;padding:17px 19px;box-shadow:0 2px 4px #15244804}
.tile strong{font-size:clamp(22px,2.1vw,31px);letter-spacing:-1px;display:block;line-height:1.4;color:var(--ink);font-variant-numeric:tabular-nums}.tile b{font-size:13px;color:var(--slate)}
.tile small{font-size:12px;color:#687695}.tile:last-child strong{color:var(--teal)}
[data-testid=stMetricValue]{font-size:clamp(21px,1.95vw,28px);letter-spacing:-.55px;font-weight:650}
[data-testid=stVerticalBlockBorderWrapper], [data-testid=stExpander]{border-radius:15px}
.st-key-performance,.st-key-demo,.st-key-inputs,.st-key-results,.st-key-checks,.st-key-matrix{background:#fff;border:1px solid var(--line);border-radius:15px;padding:20px 22px}
button[kind]{border-radius:9px}button[kind=primary]{background:#334fd1;border-color:#334fd1;color:white}
.scoreline,.result{display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:14px;color:var(--ink)}
.track{height:9px;background:#eef1f8;position:relative;border-radius:6px;margin:8px 0}.track div{height:100%;background:#405bda;border-radius:6px}.track i{position:absolute;top:-3px;bottom:-3px;width:2px;background:#172341}
.result{border-radius:11px;padding:13px 15px;flex-wrap:wrap}.attention{background:#fff1dc;color:#884b06}.positive{background:#e4f7ef;color:#036154}.empty{border:1px dashed #c5cfe0;background:#f8faff;color:#596783;padding:28px 24px;border-radius:13px;min-height:150px}.empty b{display:block;color:#283859;margin-bottom:6px}
.matrix{display:grid;grid-template-columns:repeat(15,1fr);gap:6px;margin:16px 0 12px}.matrix i{aspect-ratio:1;max-height:22px;border-radius:4px;display:block}
@media(max-width:1100px){.hero-art{width:33%;right:0}.st-key-hero{padding:28px}.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}[data-testid=stMainBlockContainer]{padding-left:1.5rem;padding-right:1.5rem}}
@media(max-width:760px){.hero-art{display:none}.hero-title,.hero-copy{max-width:100%}.st-key-hero{padding:24px}.crumb span:last-child{display:none}.tile{padding:13px}.tiles{gap:8px}.st-key-hero button{min-width:135px}[data-testid=stMainBlockContainer]{padding:3.5rem 1rem 2rem}}
</style>"""

def go(page, row=None):
    st.session_state.page = page
    if row is not None: st.session_state.picked_id = int(row)


def navigation():
    st.html(STYLE)
    current = st.session_state.setdefault("page", "Overview")
    with st.sidebar:
        st.html('<div class="brand"><div class="mark"></div><div>Fraud<em>Lab</em></div></div>')
        for i,(name,icon,group) in enumerate(PAGES):
            if group: st.html(f'<div class="group">{group}</div>')
            st.button(name, icon=f":material/{icon}:", type="primary" if current == name else "secondary",
                      key=f"nav_{i}", width="stretch", on_click=go, args=(name,))
        st.html('<div class="statusbox"><b><i class="light"></i>Models loaded</b><div class="small" style="margin-top:9px">Colab session · MLG–ULB<br>Offline academic benchmark</div></div>')
    st.html(f'<div class="crumb"><span>FraudLab &nbsp; / &nbsp; <b>{current}</b></span><span>Credit card transactions &nbsp; · &nbsp; Test period</span></div>')
    return current


def tiles(items):
    st.html('<div class="tiles">'+''.join(f'<div class="tile"><b>{k}</b><strong>{v}</strong><small>{s}</small></div>' for k,v,s in items)+'</div>')


def performance(scores):
    st.markdown("### Which model performed better?")
    st.caption("Fraud F1 on the final 20% of transactions")
    for (_,row), color in zip(scores.sort_values("F1",ascending=False).iterrows(), ["#405bda", "#1a9b89"]):
        st.html(f'<div class="scoreline"><b>{row.model}</b><b>{row.F1:.3f}</b></div><div class="track"><div style="width:{row.F1*100}%;background:{color}"></div></div><div class="small">{row.TP} caught &nbsp; · &nbsp; {row.FP} false alarms</div>')


def overview(scores, facts):
    rf = scores.iloc[1]
    with st.container(key="hero"):
        st.html('''<div class="kicker">Machine learning &nbsp; / &nbsp; Fraud detection</div>
<div class="hero-title">Credit card fraud<br>detection</div>
<div class="hero-copy">Test a payment, compare two classifiers and see how review limits change the cost of missed fraud.</div>
<div class="hero-art" aria-hidden="true"><div class="orbit"></div><div class="plastic"><div class="chip"></div><div class="digits">•••• &nbsp; •••• &nbsp; •••• &nbsp; ••••</div></div><div class="pass">✓ &nbsp; Models ready</div></div>''')
        with st.container(horizontal=True, gap="small"):
            st.button("Test a transaction", key="start", type="primary", on_click=go, args=("Testing lab",), icon=":material/play_arrow:")
            st.button("View results", key="see_results", on_click=go, args=("Model results",))
    tiles([("Transactions",f"{facts['rows']:,}","Full dataset"),("Confirmed frauds",f"{facts['frauds']:,}",f"{facts['frauds']/facts['rows']:.3%} prevalence"),
           ("Test transactions",f"{facts['test_rows']:,}",f"{facts['test_frauds']} known frauds"),("Forest precision",f"{rf.precision:.1%}",f"{rf.TP} of {rf.TP+rf.FP} alerts correct")])
    left,right = st.columns([1.13,1])
    with left, st.container(key="performance"):
        performance(scores)
    with right, st.container(key="demo"):
        st.markdown("### Explore the experiments")
        st.caption("Follow a transaction from scoring to review.")
        for name, label, icon in [("Review queue","Set a review budget","savings"),("Time replay","Replay six time windows","timeline"),("Robustness","Test the anomaly defence","shield")]:
            st.button(label, key="jump_"+icon, icon=f":material/{icon}:", width="stretch",on_click=go,args=(name,))


def comparison(scores,audit):
    st.title("Model results")
    st.caption("Thresholds maximize fraud F1 on validation. All reported outcomes below use the later test period.")
    left, right = st.columns([1,1])
    with left, st.container(key="performance"):
        performance(scores)
    with right, st.container(key="matrix"):
        st.markdown("### Where did the frauds go?")
        name = st.radio("Classifier",scores.model.tolist(),index=1,horizontal=True,key="compare_model",label_visibility="collapsed")
        flags = audit.loc[audit.Class.eq(1), "rf_flag" if name == scores.model.iloc[1] else "lr_flag"]
        dots = ''.join('<i style="background:'+('#405bda' if v else '#f4b35c')+'"></i>' for v in flags)
        st.html('<div class="matrix">'+dots+'</div>')
        st.caption(f"One tile per fraud in time order. Blue = {flags.sum()} caught. Amber = {(~flags).sum()} missed.")
    st.subheader("Test metrics")
    st.dataframe(scores[["model","threshold","precision","recall","F1","average_precision"]].round(5), hide_index=True)
    st.caption("Precision measures how many alerts were correct. Recall measures how many frauds were found. Average precision summarizes ranking across thresholds.")
    for col, (_,row) in zip(st.columns(2), scores.iterrows()):
        col.markdown("**"+row.model+"**")
        col.table(pd.DataFrame([[row.TN,row.FP],[row.FN,row.TP]],index=["Actual legitimate","Actual fraud"],columns=["Predicted legitimate","Predicted fraud"]))
    st.download_button("Export comparison",scores.to_csv(index=False),"model_comparison.csv","text/csv")
