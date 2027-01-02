'use strict';

// Geometric line drawings. Each place gets its own figure: an exploded stack for the
// overview hero, a front blueprint per card, a chip plan for the host, a bus topology
// for the deploy plan and a status emblem for the runtime. Colours come from CSS.
const nxHw = (() => {
    const COLORS = ['var(--accent)', 'var(--signal)', 'var(--ok)', 'var(--warn)'];
    const n2 = v => Number(v.toFixed(2));
    const kind = d => /SXM|H100|H200|A100|B200|GH200/i.test(d?.name || '') ? 'sxm'
        : /4080|4090|5080|5090|3090|A6000|6000 Ada|L40/i.test(d?.name || '') ? 'triple' : 'dual';
    const pct = v => Math.max(0, Math.min(100, Number(v) || 0)) / 100;
    const raw = text => ({[MARKUP]: text});

    // Straight swept blades around a hub; the group spins under [data-fan].
    function blades(cx, cy, r, count = 5) {
        let d = '';
        for (let i = 0; i < count; i++) {
            const a = i * 2 * Math.PI / count, b = a + .62;
            d += `M${n2(cx + r * .24 * Math.cos(a))} ${n2(cy + r * .24 * Math.sin(a))}L${n2(cx + r * .86 * Math.cos(b))} ${n2(cy + r * .86 * Math.sin(b))}`;
        }
        return `<g class="nxh-spin"><path class="f-line" d="${d}"/></g>`;
    }

    // ---------- overview: exploded isometric stack ----------
    const L = 200, W = 84, T = 12, GAP = 32, M = 16;
    const iso = (u, v) => [.866 * (u - v), .5 * (u + v)];
    function slab(b, y, color) {
        const type = kind(b.device), n = type === 'triple' ? 3 : type === 'dual' ? 2 : 0;
        const [fx, fy] = iso(0, W), [sx, sy] = iso(L, 0);
        let top = `<rect class="f-top" width="${L}" height="${W}"/><rect class="f-line" x="7" y="7" width="${L - 14}" height="${W - 14}"/>`;
        for (let k = 0; k < n; k++) {
            const cx = L * (k + .5) / n, r = W * .34;
            top += `<circle class="f-line" cx="${n2(cx)}" cy="${W / 2}" r="${n2(r)}"/>${blades(cx, W / 2, r)}<circle class="f-hub" cx="${n2(cx)}" cy="${W / 2}" r="${n2(r * .2)}"/>`;
        }
        if (!n) for (let k = 1; k < 14; k++) top += `<path class="f-line" d="M${n2(L * k / 14)} 14V${W - 14}"/>`;
        const rail = L * .56, lit = rail * pct(b.fill);
        return `<g style="color:${color}">
            <g transform="matrix(-.866 .5 0 1 ${n2(sx)} ${n2(y + sy)})"><rect class="f-side" width="${W}" height="${T}"/></g>
            <g transform="matrix(.866 .5 0 1 ${n2(fx)} ${n2(y + fy)})"><rect class="f-front" width="${L}" height="${T}"/>
                <path class="rail" d="M${L * .38} ${T / 2}h${rail}"/>${lit ? `<path class="lit" d="M${L * .38} ${T / 2}h${n2(lit)}"/>` : ''}
                <text x="8" y="${T - 3.4}">${esc(b.label)}</text></g>
            <g transform="matrix(.866 .5 -.866 .5 0 ${y})">${top}</g></g>`;
    }
    function stack(boards, {state = ''} = {}) {
        const list = boards, top0 = 12, base = top0 + (list.length - 1) * GAP + T + 22;
        const [bx, by] = iso(-M, -M), far = iso(L + M, W + M)[1];
        const corners = [[0, W], [L, W], [L, 0]].map(([u, v]) => iso(u, v));
        let out = `<g transform="matrix(.866 .5 -.866 .5 ${n2(bx)} ${n2(base + by)})">
                <rect class="f-faint" width="${L + 2 * M}" height="${W + 2 * M}"/>
                <path class="f-faint" d="M${M} ${W + 2 * M}v14M${L + M} ${W + 2 * M}v14M${L + 2 * M} ${M}h14M${L + 2 * M} ${W + M}h14"/></g>`;
        out += corners.map(([x, y]) => `<path class="f-faint" d="M${n2(x)} ${n2(top0 + y + T)}V${n2(base + y)}"/>`).join('');
        for (let i = list.length - 1; i >= 0; i--) out += slab(list[i], top0 + i * GAP, COLORS[i % 4]);
        out += list.map((b, i) => {
            const [x, y] = iso(L, W / 2), cy = n2(top0 + i * GAP + y + T / 2);
            return `<path class="f-lead" d="M${n2(x + 4)} ${cy}H212"/><text class="call" x="216" y="${cy + 3}">${esc(b.label)} · ${Math.round(100 * pct(b.fill))}%</text>`;
        }).join('');
        const height = base + far + 14;
        return raw(`<svg class="nxh stack" data-fan="${state}" viewBox="-96 0 386 ${n2(height)}" aria-hidden="true">${out}</svg>`);
    }

    // ---------- device bay: front blueprint ----------
    function face(d, {fill = 0, state = '', color = 'var(--accent)'} = {}) {
        const type = kind(d), n = type === 'triple' ? 3 : type === 'dual' ? 2 : 0;
        let fans = '';
        for (let k = 0; k < n; k++) {
            const span = 208 / n, cx = 14 + span * (k + .5), r = n === 3 ? 24 : 30;
            fans += `<circle class="f-line" cx="${n2(cx)}" cy="44" r="${r}"/><circle class="f-faint" cx="${n2(cx)}" cy="44" r="${r + 4}"/>
                ${blades(cx, 44, r, 7)}<circle class="f-hub" cx="${n2(cx)}" cy="44" r="5"/>`;
        }
        if (!n) for (let x = 30; x < 214; x += 8) fans += `<path class="f-line" d="M${x} 18v52"/>`;
        return raw(`<svg class="nxh face" data-fan="${state}" viewBox="0 0 240 100" style="color:${color}" aria-hidden="true">
            <path class="f-body" d="M14 10h196l12 12v60H14Z"/>
            <path class="f-line" d="M3 6h8v80H3ZM5 18h4M5 30h4M5 42h4"/>
            <path class="f-line" d="M174 10V5h28v5"/>
            ${fans}
            <path class="rail" d="M24 76h188"/>${fill ? `<path class="lit" d="M24 76h${n2(188 * pct(fill))}"/>` : ''}
            <path class="f-gold" d="M40 87h96"/><path class="f-line" d="M14 82v6h22m104 0h82v-6"/>
        </svg>`);
    }

    // ---------- host: chip plan with one cell per physical core ----------
    function chip(cores, budget) {
        const n = Math.max(1, Math.min(64, cores || 1)), side = Math.ceil(Math.sqrt(n));
        const die = 52, cell = die / side;
        let cells = '', pins = '';
        for (let i = 0; i < n; i++) {
            const x = 34 + (i % side) * cell, y = 34 + Math.floor(i / side) * cell;
            cells += `<rect class="${i < budget ? 'core on' : 'core'}" x="${n2(x + 1.2)}" y="${n2(y + 1.2)}" width="${n2(cell - 2.4)}" height="${n2(cell - 2.4)}"/>`;
        }
        for (let i = 0; i < 9; i++) {
            const p = 26 + i * 8.5;
            pins += `M${n2(p)} 8v8M${n2(p)} 104v8M8 ${n2(p)}h8M104 ${n2(p)}h8`;
        }
        return raw(`<svg class="nxh chip" viewBox="0 0 120 120" aria-hidden="true">
            <path class="f-line" d="${pins}"/>
            <rect class="f-body" x="16" y="16" width="88" height="88" rx="3"/>
            <rect class="f-faint" x="24" y="24" width="72" height="72"/>
            <path class="f-mark" d="M20 28V20h8"/>
            <rect class="f-line" x="32" y="32" width="56" height="56"/>${cells}
        </svg>`);
    }

    // ---------- deploy: host bus to each card, in pipeline order ----------
    function topo(rows, hostLabel) {
        const H = 30, G = 12, h = Math.max(70, rows.length * (H + G) + 8);
        const mid = h / 2, first = 4 + H / 2, last = 4 + (rows.length - 1) * (H + G) + H / 2;
        let out = `<rect class="f-body" x="4" y="${n2(mid - 20)}" width="40" height="40" rx="2"/>
            <rect class="f-line" x="14" y="${n2(mid - 10)}" width="20" height="20"/>
            <text x="24" y="${n2(mid + 32)}" text-anchor="middle">${esc(hostLabel)}</text>
            <path class="f-line" d="M44 ${n2(mid)}H64M64 ${n2(Math.min(first, mid))}V${n2(Math.max(last, mid))}"/>`;
        rows.forEach((r, i) => {
            const y = 4 + i * (H + G), cy = y + H / 2, w = 246 * pct(r.fill);
            // Keep the full name on its own line. Reserve the second line's right end for the metric.
            const subWidth = Math.max(0, 229 - 6 * r.value.length - 8);
            out += `<g style="color:${COLORS[i % 4]}">
                <path class="f-line" d="M64 ${cy}H82"/><circle class="f-node" cx="64" cy="${cy}" r="2.4"/>
                <rect class="f-body" x="82" y="${y}" width="246" height="${H}"/>
                ${w ? `<rect class="f-fill" x="82" y="${y}" width="${n2(w)}" height="${H}"/>` : ''}
                <path class="lit" d="M82 ${y}v${H}"/>
                <title>${esc(r.title)} · ${esc(r.sub)} · ${esc(r.value)}</title>
                <svg x="91" y="${y + 3}" width="229" height="13" overflow="hidden">
                    <text class="strong" x="0" y="9.5">${esc(r.title)}</text>
                </svg>
                <svg x="91" y="${y + 15}" width="${subWidth}" height="13" overflow="hidden">
                    <text x="0" y="9">${esc(r.sub)}</text>
                </svg>
                <text x="320" y="${y + 24}" text-anchor="end" class="strong">${esc(r.value)}</text>
                ${i < rows.length - 1 ? `<path class="f-lead" d="M300 ${y + H}v${G}m-3-4 3 4 3-4"/>` : ''}</g>`;
        });
        return raw(`<svg class="nxh topo" viewBox="0 0 332 ${n2(h)}" aria-hidden="true">${out}</svg>`);
    }

    // ---------- runtime: status emblem ----------
    function emblem(state = 'off') {
        const ring = 2 * Math.PI * 44, seg = ring / 24;
        return raw(`<svg class="nxh emblem" data-state="${state}" viewBox="0 0 120 120" aria-hidden="true">
            <circle class="f-faint" cx="60" cy="60" r="56"/>
            <path class="f-line" d="M60 0v8M60 112v8M0 60h8M112 60h8"/>
            <g class="em-spin"><circle class="em-ring" cx="60" cy="60" r="44" stroke-dasharray="${n2(seg * .72)} ${n2(seg * .28)}"/></g>
            <circle class="em-arc" cx="60" cy="60" r="36" pathLength="100" stroke-dasharray="22 78"/>
            <path class="f-body" d="M60 34l22.5 13v26L60 86 37.5 73V47Z"/>
            <use href="#n-brand" class="em-mark" x="47" y="48" width="26" height="24"/>
        </svg>`);
    }

    return {stack, face, chip, topo, emblem, kind, COLORS};
})();
