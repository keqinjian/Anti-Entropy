'use strict';
// Runs before first paint so a saved palette, custom colours or effect level never flash the default.
const nxTheme = (() => {
    const KEYS = ['bg', 'panel', 'ink', 'accent', 'signal', 'rail', 'ok', 'warn', 'err'];
    const rgb = hex => {
        const m = /^#?([0-9a-f]{6})$/i.exec(String(hex).trim());
        return m ? [0, 2, 4].map(i => parseInt(m[1].slice(i, i + 2), 16)) : null;
    };
    const hex = c => '#' + c.map(v => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, '0')).join('');
    const mix = (a, b, t) => hex(rgb(a).map((v, i) => v + (rgb(b)[i] - v) * t));
    const alpha = (a, t) => `rgba(${rgb(a).join(',')},${t})`;
    const lum = a => {
        const [r, g, b] = rgb(a).map(v => (v /= 255) <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4);
        return .2126 * r + .7152 * g + .0722 * b;
    };
    const contrast = (a, b) => {
        const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
        return (x + .05) / (y + .05);
    };
    const valid = keys => keys && KEYS.every(k => rgb(keys[k]));

    // Key colours in, every variable the stylesheet reads out.
    function derive(k) {
        const dark = lum(k.bg) < lum(k.ink);
        const bg2 = mix(k.bg, k.ink, .035), panel2 = mix(k.panel, k.ink, .04);
        const field = dark ? mix(k.panel, k.bg, .6) : mix(k.panel, '#ffffff', .6);
        const surfaces = [k.bg, bg2, k.panel, panel2, field];
        const readable = (from, toward, backgrounds = surfaces) => {
            for (let i = 0; i <= 50; ++i) {
                const color = mix(from, toward, i / 50);
                if (backgrounds.every(bg => contrast(color, bg) >= 4.55)) return color;
            }
            return toward;
        };
        const hi = readable(k.accent, k.ink);
        const railInk = lum(k.rail) < .18 ? mix(k.rail, '#ffffff', .92) : mix(k.rail, '#000000', .88);
        const whiteAccent = contrast(k.accent, '#ffffff') >= contrast(k.accent, '#000000');
        const accentInk = whiteAccent ? '#ffffff' : contrast(k.accent, '#111111') >= 4.55 ? '#111111' : '#000000';
        return {
            scheme: dark ? 'dark' : 'light',
            vars: {
                bg: k.bg, bg2, panel: k.panel, panel2,
                field,
                line: mix(k.panel, k.ink, dark ? .12 : .15), line2: mix(k.panel, k.ink, dark ? .26 : .34),
                ink: k.ink, ink2: readable(mix(k.ink, k.panel, .32), k.ink), ink3: readable(mix(k.ink, k.panel, .52), k.ink),
                accent: k.accent, 'accent-ink': accentInk, 'accent-hover': mix(k.accent, whiteAccent ? '#000000' : '#ffffff', .1),
                hi, signal: k.signal, ok: k.ok, warn: k.warn, err: k.err,
                'signal-text': readable(k.signal, k.ink), 'ok-text': readable(k.ok, k.ink),
                'warn-text': readable(k.warn, k.ink), 'err-text': readable(k.err, k.ink),
                rail: k.rail, 'rail-ink': railInk, 'rail-ink2': readable(mix(railInk, k.rail, .48), railInk, [k.rail]),
                term: mix(k.rail, '#000000', .2), 'term-ink': mix(railInk, k.rail, .14),
                grid: alpha(k.ink, dark ? .035 : .055), hover: alpha(k.ink, dark ? .05 : .045),
            },
        };
    }
    function apply(keys) {
        const root = document.documentElement, {scheme, vars} = derive(keys);
        for (const [name, value] of Object.entries(vars)) root.style.setProperty('--' + name, value);
        root.style.colorScheme = scheme;
        root.dataset.palette = 'custom';
    }
    function clear() {
        const root = document.documentElement;
        for (const name of [...root.style]) if (name.startsWith('--')) root.style.removeProperty(name);
        root.style.removeProperty('color-scheme');
    }
    function saved() {
        try {
            const keys = JSON.parse(localStorage.getItem('ae-nx-custom') || 'null');
            return valid(keys) ? keys : null;
        } catch { return null; }
    }
    const defaultPalette = document.documentElement.dataset.palette;
    return {KEYS, defaultPalette, derive, apply, clear, saved, valid, contrast, rgb, mix};
})();

try {
    const id = localStorage.getItem('ae-nx-palette');
    if (id === 'custom') {
        const keys = nxTheme.saved();
        if (keys) nxTheme.apply(keys);
    } else if (id) document.documentElement.dataset.palette = id;
    document.documentElement.dataset.fx = localStorage.getItem('ae-nx-fx') === 'lite' ? 'lite' : 'full';
} catch { /* Storage may be disabled. */ }
