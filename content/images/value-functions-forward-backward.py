import math

W, H = 720, 400
R = 18
FWD, BWD = '#444', '#2a6fb0'
FONT = "'EB Garamond', Georgia, 'Times New Roman', serif"

out = []
def add(s): out.append(s)

def shorten(p, q, r1, r2):
    (x1, y1), (x2, y2) = p, q
    dx, dy = x2 - x1, y2 - y1; d = math.hypot(dx, dy)
    return (x1 + dx * r1 / d, y1 + dy * r1 / d), (x2 - dx * r2 / d, y2 - dy * r2 / d)

def edge(p, q, color, bend=0.0, marker='f'):
    """Arrow from node p to node q; bend > 0 curves it to the left of p->q."""
    if bend == 0:
        a, b = shorten(p, q, R, R + 3)
        add(f'<path d="M{a[0]:.1f},{a[1]:.1f} L{b[0]:.1f},{b[1]:.1f}" stroke="{color}" '
            f'stroke-width="1.6" fill="none" marker-end="url(#{marker})"/>')
        return
    mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
    dx, dy = q[0] - p[0], q[1] - p[1]; d = math.hypot(dx, dy)
    c = (mx + bend * dy / d, my - bend * dx / d)
    a, _ = shorten(p, c, R, 0)
    _, b = shorten(c, q, 0, R + 3)
    add(f'<path d="M{a[0]:.1f},{a[1]:.1f} Q{c[0]:.1f},{c[1]:.1f} {b[0]:.1f},{b[1]:.1f}" '
        f'stroke="{color}" stroke-width="1.6" fill="none" marker-end="url(#{marker})"/>')

def loop(p, color, marker, a1=-75, a2=-15, reverse=False):
    t1, t2 = math.radians(a1), math.radians(a2)
    s = (p[0] + R * math.cos(t1), p[1] + R * math.sin(t1))
    e = (p[0] + (R + 3) * math.cos(t2), p[1] + (R + 3) * math.sin(t2))
    c1 = (p[0] + 55 * math.cos(t1), p[1] + 55 * math.sin(t1))
    c2 = (p[0] + 55 * math.cos(t2), p[1] + 55 * math.sin(t2))
    if reverse:
        s = (p[0] + R * math.cos(t2), p[1] + R * math.sin(t2))
        e = (p[0] + (R + 3) * math.cos(t1), p[1] + (R + 3) * math.sin(t1))
        c1, c2 = c2, c1
    add(f'<path d="M{s[0]:.1f},{s[1]:.1f} C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} '
        f'{e[0]:.1f},{e[1]:.1f}" stroke="{color}" stroke-width="1.6" fill="none" '
        f'marker-end="url(#{marker})"/>')

def stub(q, color, label, marker, dx=-34, dy=0, lx=None, ly=None):
    """A short arrow entering node q from outside (an input to the pass)."""
    p = (q[0] + dx, q[1] + dy)
    a, b = shorten(p, q, 0, R + 3)
    add(f'<path d="M{a[0]:.1f},{a[1]:.1f} L{b[0]:.1f},{b[1]:.1f}" stroke="{color}" '
        f'stroke-width="1.6" fill="none" marker-end="url(#{marker})"/>')
    add(text(p[0] + (lx or 0), p[1] + (ly or 4), label, color, size=15, anchor='end' if dx < 0 else 'start'))

def node(p, label, color):
    add(f'<circle cx="{p[0]}" cy="{p[1]}" r="{R}" fill="#fff" stroke="{color}" stroke-width="1.6"/>')
    add(text(p[0], p[1] + 6, label, '#222', size=18, italic=True))

def text(x, y, s, color='#222', size=15, anchor='middle', italic=False, weight='normal'):
    st = ' font-style="italic"' if italic else ''
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}"{st}>{s}</text>')

sub = lambda base, s: f'{base}<tspan font-size="12" dy="4">{s}</tspan><tspan dy="-4"></tspan>'

add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">')
add('<defs>')
for name, col in [('f', FWD), ('b', BWD)]:
    add(f'<marker id="{name}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
add('</defs>')
add(f'<rect width="{W}" height="{H}" fill="#fff"/>')

# column headings
add(text(205, 24, 'Backprop', '#222', size=19, weight='bold'))
add(text(205, 44, '(acyclic: one sweep)', '#777', size=15))
add(text(545, 24, 'Policy evaluation', '#222', size=19, weight='bold'))
add(text(545, 44, '(cyclic: a linear solve)', '#777', size=15))
# row labels
for y, lab, col in [(150, 'forward pass', FWD), (325, 'backward pass', BWD)]:
    add(f'<text transform="translate(22,{y}) rotate(-90)" font-family="{FONT}" font-size="16" '
        f'fill="{col}" text-anchor="middle" font-style="italic">{lab}</text>')
add('<line x1="375" y1="62" x2="375" y2="405" stroke="#ddd" stroke-width="1"/>')
add('<line x1="40" y1="238" x2="700" y2="238" stroke="#ddd" stroke-width="1"/>')

def backprop(y0, color, marker, reverse):
    X, Z1, Z2, F = (110, y0 + 55), (190, y0 + 55), (270, y0 + 5), (340, y0 + 55)
    E = [(X, Z1), (Z1, Z2), (Z2, F), (Z1, F)]
    for p, q in E:
        edge(q, p, color, marker=marker) if reverse else edge(p, q, color, marker=marker)
    for p, l in [(X, 'x'), (Z1, sub('z', '1')), (Z2, sub('z', '2')), (F, 'f')]:
        node(p, l, color)
    if reverse:
        add(text(F[0], F[1] + 42, 'seed λ<tspan font-size="12" dy="4">f</tspan><tspan dy="-4"> = 1</tspan>', color, size=15))
        add(text(X[0], X[1] + 42, 'gradient', color, size=15))
    else:
        add(text(X[0], X[1] + 42, 'input', color, size=15))
        add(text(F[0], F[1] + 42, 'output', color, size=15))

def mdp(y0, color, marker, reverse):
    S1, S2, S3 = (470, y0 + 70), (560, y0 + 10), (650, y0 + 70)
    E = [(S1, S2, 0), (S2, S3, 0), (S3, S1, 0), (S2, S1, 0)]
    # s1 <-> s2 as two curved arrows; s3 -> s1 along the bottom
    pairs = [(S1, S2, 14), (S2, S1, 14), (S2, S3, 0), (S3, S1, -0.0)]
    for p, q, bend in pairs:
        if reverse: edge(q, p, color, bend=-bend, marker=marker)
        else:       edge(p, q, color, bend=bend, marker=marker)
    loop(S3, color, marker, reverse=reverse)
    for p, l in [(S1, sub('s', '1')), (S2, sub('s', '2')), (S3, sub('s', '3'))]:
        node(p, l, color)
    if reverse:
        add(text(560, y0 + 128, 'credit flows backward along P<tspan font-size="12" dy="4">π</tspan>', color, size=15))
    else:
        stub(S1, color, 'b', marker, dx=-40)
        add(text(560, y0 + 128, 'mass flows forward along P<tspan font-size="12" dy="4">π</tspan><tspan font-size="12" dy="-11">⊤</tspan>', color, size=15))

backprop(75, FWD, 'f', reverse=False)
mdp(75, FWD, 'f', reverse=False)
backprop(255, BWD, 'b', reverse=True)
mdp(255, BWD, 'b', reverse=True)
add('</svg>')

open(__file__.replace('.py', '.svg'), 'w').write('\n'.join(out))
