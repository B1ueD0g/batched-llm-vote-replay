"""Rebuild the six vector figures from the replay design and verified evidence."""
from argparse import ArgumentParser

import json
from pathlib import Path
import re

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


WIDTH_MM = 165
INK = "#172D43"
MUTED = "#455B6C"
RULE = "#BBCBD5"
PALE = "#F1F5F8"
WHITE = "#FFFFFF"
BLUE = "#2266A5"
SKY = "#E6F1FC"
ORANGE = "#B3481F"
PEACH = "#FDEDE3"
TEAL = "#007766"
MINT = "#E2F4ED"
NEUTRAL = "#607486"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.6,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": RULE,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "pdf.compression": 6,
    "svg.fonttype": "none",
    "svg.hashsalt": "tape-aligned-replay",
    "mathtext.fontset": "dejavusans",
    "savefig.facecolor": WHITE,
}


def read_json(evidence, relative):
    if relative == 'reversal':
        cases = [json.loads(r) for r in (evidence/'metal/results/pairs.jsonl').read_text().splitlines()]
        rows = [r for r in cases if r['cohort']=='jss_apc_off_reset' and
                (r['question'][-4:],r['batch']) in (('0437',7),('0863',6))]
        assert len(rows)==2
        return rows
    return json.loads((evidence / relative).read_text(encoding="utf-8"))


def figure(height_mm):
    return plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4))



from matplotlib.patches import PathPatch, Polygon, Circle
from matplotlib.path import Path as Curve
from matplotlib import patheffects as fx

def page(h):
    f=figure(h)
    a=f.add_axes((0,0,1,1))
    a.set(xlim=(0,165), ylim=(h,0))
    a.set_axis_off()
    return f,a

def txt(a,x,y,s,size=8.7,col=INK,b=False,ha='left',**kw):
    return a.text(x,y,s,ha=ha,va='center',color=col,fontsize=size,
                  fontweight='bold' if b else 'regular',zorder=12,**kw)

def stroke(a,x,y,u,v,c=RULE,w=.7,ls='-',z=2):
    a.plot([x,u],[y,v],color=c,lw=w,ls=ls,solid_capstyle='round',zorder=z)

def block(a,x,y,w,h,c,edge='none',lw=.75,z=1):
    a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor=edge,lw=lw,zorder=z))

def head(a,x,y,letter,title):
    txt(a,x,y,letter,11.5,INK,True)
    txt(a,x+6,y,title,10.4,INK,True)

def flow(a,x,y,u,v,c=BLUE,w=1.35,vertical=False,tip=True,z=4):
    pts=[(x,y),(x,y+(v-y)*.55),(u,v-(v-y)*.55),(u,v)] if vertical else [
         (x,y),(x+(u-x)*.52,y),(u-(u-x)*.52,v),(u,v)]
    p=Curve(pts,[1,4,4,4])
    q=FancyArrowPatch(path=p,arrowstyle='-|>' if tip else '-',mutation_scale=9,
                      linewidth=w,color=c,zorder=z,capstyle='round')
    q.set_path_effects([fx.Stroke(linewidth=w+1.8,foreground=WHITE),fx.Normal()])
    a.add_patch(q)

def motivation(evidence):
    data=read_json(evidence,'metal/results/followup/fresh-verified.json')
    case=next(r for r in data['cases'] if r['question']=='GSM8K-test-0437' and r['batch']==0)
    shared,iso=[case['views'][n] for n in ('shared','isolated')]
    assert case['arm_repetitions']==2 and case['stable'] and case['case_supported_exact']
    assert shared['labels']==['2.5','2.5','15','2.5','15']
    assert iso['labels']==['2.5','2.5','15','15','15']
    assert [r['state']['answer'] for r in (shared,iso)]==['2.5','15']
    assert [r['prefill_rows'] for r in (shared,iso)]==[178,690]
    assert shared['hits_by_slot']==[0]+4*[128] and iso['hits_by_slot']==[0]*5
    f,a=page(71)
    head(a,1,4,'a','Which vote moved?')
    txt(a,103,4,'GSM8K 0437',8.7,MUTED,False,'right')
    head(a,110,4,'b','Prefill work')
    stroke(a,106.2,1.8,106.2,68.7)
    for x,cap in ((1,'Shared cache'),(102.5,'Isolated by slot')):
        txt(a,x,13,cap,9.3,INK,True,'left' if x<2 else 'right')
    stroke(a,1,8.5,102.5,8.5);stroke(a,110,8.5,164,8.5)
    ys1={1:22,2:29,4:36,3:48,5:55}
    ys2={1:22,2:29,3:41,4:48,5:55}
    for i in (1,2,5,3,4):
        y,v=ys1[i],ys2[i]
        color=ORANGE if i<=2 else TEAL
        if i==4: color=BLUE
        def curve(c,w,z):
            a.add_patch(PathPatch(Curve([(25,y),(51,y),(53,v),(79,v)],[1,4,4,4]),lw=w,
                                  edgecolor=c,capstyle='butt',facecolor='none',zorder=z))
        curve(WHITE,17,5 if i==4 else 2)
        curve(color if i==4 else ('#F6D7C5' if i<=2 else '#BEE3D8'),15.2,6 if i==4 else 3)
        for x,yy in ((25,y),(79,v)):
            txt(a,x+(6 if x==25 else -6),yy,'Slot '+str(i),8.35,WHITE if i==4 else INK,i==4,'center')
    for side,r in enumerate([shared,iso]):
        for val,c in [('2.5',ORANGE),('15',TEAL)]:
            yy=[(ys1,ys2)[side][j+1] for j,t in enumerate(r['labels']) if t==val]
            x=22.9 if not side else 81.1
            mid=sum(yy)/len(yy)
            stroke(a,x,min(yy)-2.8,x,max(yy)+2.8,c,2.6)
            tx=11.3 if not side else 92.4
            txt(a,tx,mid-2.65,val,11.2,c,True,'center')
            txt(a,tx,mid+2.85,str(len(yy))+' votes',8.5,MUTED,False,'center')
    block(a,1,61,49.0,8.5,PEACH);block(a,53.5,61,49,8.5,MINT)
    txt(a,25.5,65.3,'Wrong answer   2.5',9.1,ORANGE,True,'center')
    txt(a,78,65.3,'Correct answer   15',9.1,TEAL,True,'center')
    txt(a,110,13,'Rows per call',9.3,INK,True)
    for row,name,y,c in [(shared,'Shared',19.7,ORANGE),(iso,'Isolated',32.4,TEAL)]:
        txt(a,110,y,name,8.65)
        txt(a,163.4,y,str(row['prefill_rows']),9.15,c,True,'right')
        block(a,110,y+3.1,53.5*row['prefill_rows']/700,3.6,c)
    for tick in [0,350,700]:
        x=110+53.5*tick/700
        stroke(a,x,41,x,42.3,MUTED,.6)
        txt(a,x,45,str(tick),8.25,MUTED,False,'left' if tick==0 else ('right' if tick==700 else 'center'))
    stroke(a,110,41,163.5,41,MUTED,.65)
    txt(a,110,52,'Reused tokens per slot',8.8,INK,True)
    for row,name,y in [(shared,'Shared',59),(iso,'Isolated',66)]:
        txt(a,110,y,name,8.25,MUTED)
        for i,v in enumerate(row['hits_by_slot']):
            x=126.6+i*8.25
            block(a,x-3.96,y-2.95,7.92,5.9,SKY if v else PALE)
            txt(a,x,y,str(v),8.2,BLUE if v else MUTED,False,'center')
    return f

def method():
    f,a=page(83)
    sets=[(INK,PALE),(TEAL,MINT),(ORANGE,PEACH)]
    xs=[33.6,78.6,123.6]
    for i,(y,label_,sub) in enumerate([(19,'Anchor','input tape'),(48,'Donor call','output slot'),(73,'Reference','anchor 0')]):
        txt(a,1,y-2,label_,9.1,INK,True)
        txt(a,1,y+3,sub,8.4,MUTED)
    for j,base in enumerate(xs):
        x=lambda r:base+13*r
        if j: stroke(a,base-9.2,2,base-9.2,79,RULE,.6,(0,(3,3)))
        head(a,base-5.6,4,'abc'[j],f'Slot {j}')
        txt(a,base+31.5,4,('No shift' if not j else f'Shift +{j}'),8.5,MUTED,False,'right')
        for r in (2,1,0):
            d=(r+j)%3
            xx=x(r);dx=x(d)
            col,fill=sets[r]
            flow(a,xx,24.3,dx,40.6,BLUE if r==0 else '#879AA8',1.7 if r==0 else .95,True,True,8-r)
            if r==0:flow(a,dx,54.1,base+13,67.4,BLUE,1.65,True)
            txt(a,xx,11.5,'r = '+str(r),8.4,BLUE if r==0 else MUTED,r==0,'center')
            block(a,xx-5.75,15.1,11.5,8.1,BLUE if r==0 else fill,BLUE if r==0 else RULE)
            txt(a,xx,19.2,f'U[{r},{j}]',8.45,WHITE if r==0 else col,True,'center')
            block(a,dx-5.75,42.3,11.5,10.8,SKY if r==0 else WHITE,BLUE if r==0 else RULE,1.1 if r==0 else .7)
            txt(a,dx,45.2,'d = '+str(d),8.25,BLUE if r==0 else MUTED,False,'center')
            txt(a,dx,50.6,f'R[{d},{j}]',8.45,BLUE if r==0 else INK,r==0,'center')
        block(a,base-3,68.5,32,9,SKY)
        txt(a,base+13,73,f'Z[0,{j}] = R[{j},{j}]',8.9,BLUE,True,'center')
    txt(a,1,32,'Route',9.1,INK,True)
    txt(a,1,37,'d = (r + j)',8.4,MUTED)
    txt(a,1,41.3,'mod 3',8.4,MUTED)
    return f


def overview():
    f,a=page(98)
    # The three-slot example is schematic. Letters stand for tapes, not labels.
    def token(x,y,s,c=BLUE,active=True):
        block(a,x-4.4,y-3.1,8.8,6.2,c if active else PALE,c if active else RULE,.65)
        txt(a,x,y,s,9.05,WHITE if active else MUTED,active,'center')
    def doc(x,y,col=INK):
        a.add_patch(Polygon([(x,y),(x+7.4,y),(x+10.4,y+3),(x+10.4,y+13.2),(x,y+13.2)],
                            closed=True,ec=col,fc=WHITE,lw=1,zorder=3))
        for i,w in enumerate([5.8,7,5]):
            stroke(a,x+1.7,y+5+2.5*i,x+1.7+w,y+5+2.5*i,col,.8,z=4)
        stroke(a,x+7.4,y+.1,x+7.4,y+3,col,.8,z=4)
        stroke(a,x+7.4,y+3,x+10.3,y+3,col,.8,z=4)
    head(a,1,4,'a','Compare configurations')
    head(a,85,4,'b','Replace companions')
    stroke(a,81.3,1.8,81.3,48.5)
    for x,s in [(1,'Same tapes in two physical calls'),(85,'One profile, three physical donors')]:
        txt(a,x,11,s,8.7,MUTED)
    # Configuration comparison retains the whole input.
    for y,n in [(22,'APC off'),(34,'APC on')]:
        txt(a,1,y,n,8.55,INK,True)
        for j,ch in enumerate('abc'):
            token(21.4+j*10.1,y,ch)
        flow(a,47.7,y,54.6,y,INK,1.0)
        for j in range(3):
            x=56.4+j*6.8
            block(a,x,y-3,5.5,6,SKY,BLUE)
            for r,L in enumerate([3.6,2.8,3.4]):
                stroke(a,x+1,y-1.55+r*1.55,x+1+L,y-1.55+r*1.55,BLUE,.65,z=4)
    txt(a,31.5,44.2,'Fixed order',8.6,BLUE,True,'center')
    txt(a,65.7,44.2,'Intact outputs',8.6,INK,True,'center')
    # Zero-indexed donors. Selected coordinates form the reference for row zero.
    for i,row in enumerate(('ahf','dbi','gec')):
        y=19.5+8.4*i
        txt(a,85,y,'D'+str(i),8.55,MUTED,True)
        for j,ch in enumerate(row):
            token(98.4+j*10.2,y,ch,TEAL,i==j)
        flow(a,124.9,y,143,20.5+i*7.4,TEAL,1.05)
        txt(a,134,y-2.75,'Slot '+str(i),8.2,MUTED,False,'center')
        block(a,144.8,17.4+i*7.4,12.2,6.2,MINT,TEAL)
        txt(a,150.9,20.5+i*7.4,f'R[{i},{i}]',8.55,TEAL,True,'center')
    stroke(a,158.7,16.9,158.7,39,TEAL,1.2)
    stroke(a,157,16.9,158.7,16.9,TEAL,1.2)
    stroke(a,157,39,158.7,39,TEAL,1.2)
    txt(a,108.6,44.2,'Target tapes',8.6,TEAL,True,'center')
    txt(a,146,44.2,'Selected outputs',8.6,INK,True,'center')
    for x,c in [(40.5,BLUE),(124,TEAL)]:
        flow(a,x,47.6,x,53.7,c,1.2,True)
    block(a,1,54.4,163,10.7,INK)
    txt(a,5,59.8,'Check each record',9.4,WHITE,True)
    txt(a,44,59.8,'Request ID   +   slot   +   random stream',8.8,WHITE)
    stroke(a,106.5,56.6,106.5,63,'#7992A7',.7)
    txt(a,109.5,59.8,'Missing evidence',8.35,WHITE)
    a.add_patch(FancyArrowPatch((134,59.8),(142,59.8),arrowstyle='-|>',mutation_scale=10,color=WHITE,lw=.85,zorder=8))
    txt(a,161,59.8,'Unknown',8.65,WHITE,True,'right')
    head(a,1,72,'c','Trace the decision')
    # A parse failure remains an observed result, unlike absent evidence.
    txt(a,161,72,'Replay the voter without the model',8.7,MUTED,False,'right')
    doc(2,80)
    txt(a,15,83.4,'Outputs',9,INK,True)
    txt(a,15,90.1,'Tokens and stop',8.4,MUTED)
    flow(a,40,86.6,45.8,86.6,INK,1.05)
    for i,text in enumerate(['15','–']):
        block(a,48,80.1+6.95*i,8,5.8,SKY if i==0 else PALE,BLUE if i==0 else MUTED)
        txt(a,52,83.1+6.95*i,text,8.5,BLUE if i==0 else INK,True,'center')
    txt(a,59,83.4,'Parsed labels',9,INK,True)
    txt(a,59,90.1,'Value or failure',8.4,MUTED)
    flow(a,82.5,86.6,88.3,86.6,INK,1.05)
    for i,r in enumerate([2,1,3]):
        block(a,91+3.5*i,92-3.65*r,2.4,3.65*r,[MUTED,BLUE,TEAL][i])
    stroke(a,90.2,92.4,101.2,92.4,INK,.7)
    txt(a,103,83.4,'Vote',9,INK,True)
    txt(a,103,90.1,'Answer or abstain',8.4,MUTED)
    flow(a,129,86.6,134.4,86.6,INK,1.05)
    txt(a,150,83.4,'Voter tests',9,INK,True,'center')
    txt(a,150,90.1,'Pins and mixtures',8.4,MUTED,False,'center')
    return f


def equal_budget(evidence):
    """Compare the matched subset and all reached anchors without pooling them."""
    raw = read_json(evidence, "metal/results/summary.json")
    fig = figure(78)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 165), ylim=(78, 0))
    ax.set_axis_off()

    def text(x, y, s, size=8.6, color=INK, bold=False, ha="center"):
        return ax.text(x, y, s, fontsize=size, color=color,
                       ha=ha, va="center", fontweight="bold" if bold else "normal", zorder=5)

    def rule(x, x2, y, color=RULE, lw=0.65):
        ax.plot([x, x2], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=1)

    methods = (("exact", "Exact repeat"), ("cyc", "Cyclic"), ("single", "Single-target"))
    panels = ((24.5, "a", "Common anchors", "1 per question"),
              (96.5, "b", "All anchors reached", "1 or 5 per question"))
    for x, panel, title, coverage in panels:
        text(x - 1.7, 3.3, panel, 10.6, INK, True, "left")
        text(x + 2.8, 3.3, title, 9.7, INK, True, "left")
        text(x + 66.5, 3.3, coverage, 8.5, MUTED, False, "right")
        rule(x - 1.7, x + 66.5, 6.5, INK, 0.8)
        text(x + 15.4, 9.8, "Terminal changes", 8.9, INK, True)
        text(x + 51, 9.8, "Vote changes", 8.9, INK, True)
        rule(x - 1.7, x + 34.1, 12.4, RULE, 0.55)
        rule(x + 36.0, x + 66.5, 12.4, RULE, 0.55)
        for offset, tick in ((0, "0%"), (9.5, "0.6%"), (19, "1.2%")):
            text(x + offset, 15.3, tick, 8.3, MUTED)
        text(x + 28.8, 15.3, "Slots", 8.3, MUTED)
        text(x + 40.8, 15.3, "Votes", 8.3, MUTED)
        text(x + 57.0, 15.3, "Transition", 8.3, MUTED)
    text(1.2, 15.3, "Method", 8.6, MUTED, True, "left")
    removed, introduced = [], []
    for profile, heading, band in (("off", "APC off", 20.6), ("reset", "APC reset-on", 47.5)):
        ax.add_patch(Rectangle((0.4, band - 2.5), 164.2, 5.0,
                               facecolor=PALE, edgecolor="none", zorder=0))
        text(1.2, band, heading, 8.7, INK, True, "left")
        for row_number, (key, method) in enumerate(methods):
            y = band + 6.1 + 6.7 * row_number
            text(1.2, y, method, 8.8, INK, False, "left")
            for col, (x, _, _, _) in enumerate(panels):
                row = (raw["common_opportunity"][profile]["methods"][key] if col == 0
                       else raw["tests"][f"jss_{key}_{profile}"])
                votes, slots = row["observed"], row["terminal_opportunities"]
                nt, nv = row["terminal_changes"], row["decision_changes"]
                assert votes == (50 if col == 0 or key == "single" else 250)
                assert row["unknown"] == 0 and slots == 5 * votes
                assert 0 <= nt <= 0.012 * slots and nv == len(row["changed_rows"]) <= 1
                stop = x + 19 * nt / (0.012 * slots)
                rule(x, x + 19, y, RULE, 0.75)
                for tick in (x, x + 9.5, x + 19):
                    ax.plot([tick, tick], [y - 0.8, y + 0.8], lw=0.65, color=RULE, zorder=1)
                rule(x, stop, y, BLUE, 1.5)
                ax.plot(stop, y, marker="o", ms=5.2, markeredgewidth=1,
                        mec=BLUE if nt else MUTED, mfc=BLUE if nt else WHITE, zorder=4)
                text(x + 28.8, y, f"{nt}/{slots:,}", 8.6, INK if nt else MUTED)
                accent, change = MUTED, "—"
                if nv:
                    case, = row["changed_rows"]
                    a, b = (case[s]["answer"] for s in ("before", "after"))
                    assert (a is None) != (b is None)
                    assert "wrong_release" in {case[s]["state"] for s in ("before", "after")}
                    accent = ORANGE if a is None else TEAL
                    change = f"{a or 'Abstain'} → {b or 'Abstain'}"
                    if col == 1:
                        if b is None:
                            removed.append(str(a))
                        else:
                            introduced.append(str(b))
                text(x + 40.8, y, f"{nv}/{votes}", 8.6, accent, bool(nv))
                text(x + 57.0, y, change, 8.5, accent, bool(nv))
    rule(0.5, 164.5, 71)
    assert len(removed) == 2 and len(introduced) == 1
    text(1.2, 74.9, "50 questions · 250 calls per method and profile", 8.4, MUTED, False, "left")
    text(97.6, 74.9, "Wrong answers withheld   " + " and ".join(removed), 8.5, TEAL, True)
    text(162.9, 74.9, "New wrong answer   " + introduced[0], 8.5, ORANGE, True, "right")
    return fig


def reversal(evidence):
    """Two observed endpoints per panel, with every one-label rollback."""
    cases = read_json(evidence, "reversal")
    keys = {(str(r["question"])[-4:], int(r["batch"])): r for r in cases}
    fig = figure(86)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 165), ylim=(0, 86))
    ax.set_axis_off()

    def text(x, y, s, c=INK, sz=8.7, bold=False, ha="center"):
        ax.text(x, y, s, ha=ha, va="center", color=c, fontsize=sz,
                weight="bold" if bold else "normal", zorder=6)

    def mark(x, y, release, size):
        c = ORANGE if release else BLUE
        ax.plot(x, y, marker="o", markersize=size, markeredgewidth=1.35,
                markeredgecolor=c, markerfacecolor=c if release else WHITE,
                linestyle="none", zorder=4)

    for col, key in enumerate((("0437", 7), ("0863", 6))):
        row = keys[key]
        x, z = row["x"], row["z"]
        assert len(x) == len(z) == 5 and None not in x + z
        assert [j+1 for j in range(5) if x[j] != z[j]] == [2, 4]
        y = z[1]
        assert z[3] == y != row["gold"]
        L = 1.5 + 84*col
        C = L + 39
        text(L, 82.6, f"{chr(97+col)}   GSM8K {key[0]}  /  batch {key[1]}",
             sz=10.0, bold=True, ha="left")
        text(L+78, 82.6, f"Gold answer  {row['gold']}", MUTED, ha="right")
        for h in (79.2, 60.4, 18.4):
            ax.plot([L, L+78], [h, h], color=RULE, lw=.7)
        for h, caption in ((76, "Slot"), (70.3, "Reset-on"), (64.6, "Off")):
            text(L, h, caption, MUTED, 8.5, ha="left")
        for j in range(5):
            X = L + 22 + j*12.45
            changed = x[j] != z[j]
            if changed:
                ax.add_patch(Rectangle((X-5.8, 61.5), 11.6, 11.6, color=PALE, lw=0))
            text(X, 76, str(j+1), INK if changed else MUTED, 8.5, changed)
            text(X, 70.3, z[j], ORANGE if changed else INK, 9.0, changed)
            text(X, 64.6, x[j], INK, 9.0, changed)

        # A horizontal move reverts slot 2, a vertical move reverts slot 4.
        left, right = C-15.5, C+15.5
        top, bottom = 55, 24
        states = {}
        for b, d in ((0, 0), (1, 0), (0, 1), (1, 1)):
            v = list(z)
            if b:
                v[1] = x[1]
            if d:
                v[3] = x[3]
            votes = v.count(y)
            assert not any(v.count(a) >= 3 for a in set(v) if a != y)
            states[b, d] = votes
        assert tuple(states.values()) == ((4, 3, 3, 2), (3, 2, 2, 1))[col]
        for start, end in (((left, top), (right, top)), ((left, bottom), (right, bottom)),
                           ((left, top), (left, bottom)), ((right, top), (right, bottom))):
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", linewidth=1.1,
                                         mutation_scale=10.2, shrinkA=14.5, shrinkB=14.5,
                                         color=MUTED, zorder=2))
        for (b, d), count in states.items():
            X, Y = (left, right)[b], (top, bottom)[d]
            action = count >= 3
            mark(X, Y, action, 21)
            text(X, Y, str(count), WHITE if action else BLUE, 10.4, True)
            caption = { (0,0): "Reset-on", (1,0): "Revert 2",
                        (0,1): "Revert 4", (1,1): "Off" }[b,d]
            text(X+(5.5 if b else -5.5), Y, caption, INK, 8.5, False,
                 "left" if b else "right")
        text(C, 44.4, "Votes for", MUTED, 8.6)
        text(C, 39.4, y, INK, 12.0, True)
        text(C, 34.1, "Threshold  3", MUTED, 8.5)
        need_both = states[1, 0] >= 3
        text(L+0.3, 13.5, "Revert to abstain", INK, 8.5, False, "left")
        text(L+25.6, 13.5, "2 and 4" if need_both else "2 or 4", BLUE, 9.2, True, "left")
        text(L+43, 13.5, "Pin to release", INK, 8.5, False, "left")
        text(L+64, 13.5, "2 or 4" if need_both else "2 and 4", ORANGE, 9.2, True, "left")
    mark(50.8, 4.5, True, 7)
    text(54.6, 4.5, "Wrong answer", ha="left")
    mark(92.3, 4.5, False, 7)
    text(96, 4.5, "Abstention", ha="left")
    return fig


def offline_coverage(evidence):
    """Compare orderings at equal aggregate cost, using certificate priority as zero."""
    data = read_json(evidence, "voter/prospective/apc/results.json")["experiments"]
    study = [row for row in data if row["stratum"] == "APC-50-off-reset"]
    baseline = next(row for row in study if row["extra_budget_per_pair"] == "0"
                    and row["test_selection"] == "endpoint_only")
    assert baseline["actual_unique_calls"] == 745 and baseline["mutant_pair_detections"] == 1201
    exhaustive = next(row for row in study if row["test_selection"] == "exhaustive")
    assert (exhaustive["actual_unique_calls"], exhaustive["endpoint_escape_pair_detections"]) == (1065, 88)
    observed = read_json(evidence, "voter/inspect-ai/prospective-results.json")
    repair = observed["results"]["grade_projected"]
    assert repair["pairs"] == 500 and repair["with_differences_any_mix"] == 56
    assert repair["with_differences_at_endpoint"] == 52
    inspect_curves = repair["coverage"]
    inspect_base = inspect_curves["endpoint_only"]["2"]
    assert inspect_base["voter_inputs"] == 631 and inspect_base["detected_pairs"] == 52

    def artificial(key):
        return sorted((row["actual_unique_calls"] - baseline["actual_unique_calls"],
                       row["endpoint_escape_pair_detections"])
                      for row in study if row["test_selection"] == key)

    def historical(key):
        return sorted((row["voter_inputs"] - inspect_base["voter_inputs"],
                       row["detected_pairs"] - inspect_base["detected_pairs"])
                      for row in inspect_curves[key].values())

    fig = figure(92)
    grid = fig.add_gridspec(1, 2, left=.080, right=.981, bottom=.342, top=.835, wspace=.2525)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    specs = [
        ("a", "Artificial voter variants", "Pair–variant detections", artificial,
         [("minimum_certificate", "Minimum certificate then coverage"),
          ("greedy_coverage", "Greedy coverage"),
          ("first_change", "First changed slot"),
          ("greedy_certificate", "Greedy deletion then coverage")],
         (0, 94, 188, 242, 302), (-8, -4, 0, 4, 8), (-10.7, 10.7)),
        ("b", "Inspect AI grades", "Distinguishing pairs", historical,
         [("certificate_then_margin", "Minimum certificate then margin"),
          ("threshold_margin", "Majority margin"),
          ("nearest_endpoints", "Nearest endpoint")],
         (0, 34, 68, 80), (0, 1, 2, 3), (-.5, 3.75)),
    ]
    styles = [(BLUE, "s", "-"), (ORANGE, "^", "-"), (TEAL, "o", (0, (4, 2))),
              (MUTED, "D", (0, (1, 1.8)))]
    # Label only selected differences, deriving all coordinates and values from the files.
    offsets = {"a": {1: (3, 8), 2: (2, -5), 3: (3, -8)}, "b": {1: (1, 5), 2: (1, 5)}}
    for ax, (panel, heading, ylabel, source, methods, ticks, yticks, bounds) in zip(axes, specs):
        ax.set_label(panel)
        ref = source(methods[0][0])
        xs, gains = zip(*ref)
        if panel == "a":
            assert xs == (0, 94, 188, 242, 302) and gains == (0, 42, 72, 78, 88)
        else:
            assert xs == (0, 34, 68, 71, 80) and gains == (0, 1, 4, 4, 4)
        ax.set(xlim=(-.025*xs[-1], 1.023*xs[-1]), ylim=bounds, xticks=ticks, yticks=yticks)
        ax.set_yticklabels([f"{v:+d}".replace("-", "−") if v else "0" for v in yticks])
        ax.tick_params(axis="both", length=0, pad=3.1, labelsize=8.5)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE, linewidth=.56, alpha=.74)
        ax.set_xlabel("Additional voter inputs", fontsize=8.8, labelpad=3.3)
        ax.set_ylabel(ylabel, fontsize=8.8, labelpad=3.4)
        ax.text(-.165, 1.25, panel, fontsize=11, fontweight="bold", transform=ax.transAxes, va="center")
        ax.text(-.052, 1.25, heading, fontsize=10, fontweight="bold", transform=ax.transAxes, va="center")
        ax.text(-.052, 1.119, "Difference from minimum-certificate priority", fontsize=8.7, color=MUTED,
                transform=ax.transAxes, va="center")
        handles = []
        for j, ((key, name), (color, symbol, pattern)) in enumerate(zip(methods, styles)):
            x, y = zip(*source(key))
            assert x == xs and y[0] == 0 and y[-1] == (88 if panel == "a" else 4)
            if panel == "b":
                assert y[2:] == (4, 4, 4)
            dy = [v - b for v, b in zip(y, gains)]
            end = len(xs) if panel == "a" else 3
            marks = [i for i in range(1, end - 1) if j == 0 or dy[i]]
            ax.plot(x[:end], dy[:end], color=color, linestyle=pattern, linewidth=1.44,
                    marker=symbol, markeredgewidth=1.1, markevery=marks, markersize=4.7,
                    markerfacecolor=WHITE if j > 0 else color, zorder=5 - j)
            if j in offsets[panel]:
                pos, offset = offsets[panel][j]
                value = dy[pos]
                ax.annotate(f"{value:+d}".replace("-", "−"), (x[pos], value), xytext=(0, offset),
                            textcoords="offset points", va="bottom" if offset > 0 else "top",
                            ha="center", fontsize=8.8, color=color, fontweight="bold")
            handles.append(Line2D([0], [0], color=color, linestyle=pattern, linewidth=1.44,
                                  marker=symbol, markeredgewidth=1.1, markersize=4.7,
                                  markerfacecolor=WHITE if j > 0 else color, label=name))
        common = (0, 302) if panel == "a" else (0, 68, 71, 80)
        if panel == "b":
            ax.plot(common[1:], [0]*3, color=INK, linewidth=1.1)
            handles.append(Line2D([0], [0], color=INK, linestyle="none", marker="o",
                                  markersize=4, markeredgewidth=0, label="All orderings tied"))
        ax.scatter(common, [0]*len(common), s=16, color=INK, zorder=7, linewidth=0)
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-.06, -.277),
                  handletextpad=.78, borderaxespad=0, labelspacing=.38,
                  fontsize=8.5, frameon=False, handlelength=2.3)
    return fig


def save_editable_svg(fig, destination):
    """Keep preview text in native viewBox units, with no external DTD."""
    fig.savefig(destination, metadata={"Date": None})
    document = destination.read_text(encoding="utf-8")
    document = re.sub(r'<!DOCTYPE svg PUBLIC [^>]+>\s*', '', document)
    # In Matplotlib's viewBox one user unit corresponds to one PDF point.
    document = re.sub(r'<text style="([^"]*?)font-size: ([\d.]+)px; ',
                      r'<text font-size="\2" style="\1', document)
    destination.write_text(document, encoding="utf-8")



def main():
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile
    parser = ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--base",type=Path,help="Path to extracted primary release 1.0.0")
    parser.add_argument("--output",type=Path,required=True,help="Destination for the six vector figures")
    parser.add_argument("--qa-dir",type=Path,help="Destination for editable SVGs and print previews")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.qa_dir:
        args.qa_dir.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as td, mpl.rc_context(STYLE):
        if args.base:
            base=args.base
        else:
            base=Path(td)
            import hashlib
            source=here.parent/'JSS-replay-1.0.0.zip'
            assert hashlib.sha256(source.read_bytes()).hexdigest()=='3e7ed143af4905f60d048daa96944936166fbed75f9738206934e0067976ad05'
            with ZipFile(source) as z:
                z.extractall(base)
        evidence=base/'data'
        figures=[('motivation',motivation(evidence)),('overview',overview()),('method',method()),
                 ('equal_budget',equal_budget(evidence)),('reversal',reversal(evidence)),
                 ('offline_coverage',offline_coverage(evidence))]
        for name,fig in figures:
            fig.canvas.draw()
            fig.savefig(args.output / (name+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None})
            if args.qa_dir:
                save_editable_svg(fig,args.qa_dir / (name+'.svg'))
                fig.savefig(args.qa_dir / (name+'.png'),dpi=300)
            plt.close(fig)

if __name__=='__main__':
    if not __debug__: raise SystemExit('Run without -O or PYTHONOPTIMIZE.')
    main()
