'use strict';

function drawOrbit(canvas) {
    // Redraw only on initialization and palette changes.
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const signal = document.documentElement.dataset.palette && getComputedStyle(canvas).getPropertyValue('--signal').trim();
    const tint = (hex, alpha = hex.slice(7)) => signal ? signal + alpha : hex;
    const scale = 1.75;
    canvas.width = 1000 * scale;
    canvas.height = 520 * scale;
    ctx.scale(scale, scale);
    ctx.translate(500, 260);
    const pi = Math.PI, tau = pi * 2;
    let seed = 9731;
    const rnd = () => ((seed = Math.imul(seed, 1664525) + 1013904223 >>> 0) / 4294967296);
    const jitter = () => (rnd() + rnd() + rnd() - 1.5);
    const dot = (x,y,w,h=w) => ctx.fillRect(x,y,w,h);
    const glow = (x,y,r,stops) => {
        const light = ctx.createRadialGradient(x,y,0,x,y,r);
        stops.forEach(([t,c]) => light.addColorStop(t,c));
        ctx.fillStyle = light;
        ctx.fillRect(x-r,y-r,2*r,2*r);
    };
    const line = (x,y,a,b) => {
        ctx.beginPath();
        ctx.moveTo(x,y);
        ctx.lineTo(a,b);
        ctx.stroke();
    };
    ctx.save();
    ctx.rotate(-.28);
    glow(0,0,335,[[0,tint('#c3ee4420')],[.6,tint('#bdda530b')],[1,tint('#a4d35100')]]);
    ctx.globalCompositeOperation = 'lighter';
    for (let i=0; i<5200; ++i) {
        const s = rnd() ** 6, x = jitter()*440, y = jitter()*250;
        ctx.fillStyle = i%5 ? '#e6ebd0' : tint('#c7ff23');
        ctx.globalAlpha = s*.75 + .12;
        dot(x,y,.4 + .9*s);
        if (s>.978) { dot(x-3,y+.4,7,.45); dot(x+.45,y-3,.45,7); }
    }
    // Distant material bends up and over the dark centre, the foreground
    // crosses below it. Sparse trails stay individually legible at 1×.
    function disc(front) {
        const bands = front ? 178 : 245;
        for (let j=0;j<bands;++j) {
            const u = (j + rnd()) / bands;
            const r = 126 + 365*u*u;
            const color = j%5===1 ? '#effdf8' : j%3 ? tint('#dfff25') : tint('#88c237','be');
            const w = .3 + rnd()*.9;
            const strand = j%5===2;
            ctx.strokeStyle = ctx.fillStyle = color;
            ctx.lineWidth = strand ? w*.75 : .4;
            ctx.beginPath();
            for(let k=0;k<=340;++k) {
                const t = k*pi/340, d = Math.sin(t);
                const twist = .55*Math.sin(5*t+u*31)+.45*Math.cos(t*11+u*27);
                const x = Math.cos(t)*r + twist * u*4;
                const lift = 70 + (r-117)*.12;
                const y = front ? d*(lift+twist*6) :
                    -d*(r*.09 + (112+55*u)*Math.exp(-((x*x)/(r*94))) + twist*7);
                const f = (1-u**1.35) * (.64 + .36*Math.cos(9*t + u*112));
                const spread = (front ? 3 : 6) + (u*u)*21;
                ctx.globalAlpha = Math.min(1, f*rnd()*(front ? 1.22 : 1.02));
                dot(x+spread*jitter(), y+spread*jitter(), w*(1.15+d),w);
                if (strand) ctx.lineTo(x,y);
            }
            if (strand) {
                ctx.globalAlpha = (1-u)*(.24+rnd()*.31);
                ctx.stroke();
            }
        }
    }
    disc(false);
    ctx.globalAlpha=1;
    glow(0,0,195,[[0,'#0000'],[.48,tint('#d8ff2400')],[.59,tint('#ddff3525')],[.7,tint('#d8fe1709')],[1,'#0000']]);
    ctx.globalCompositeOperation='source-over';
    ctx.beginPath();
    ctx.arc(0,0,109,0,tau);
    ctx.fillStyle='#090c0e';
    ctx.fill();
    ctx.globalCompositeOperation='lighter';
    for(const [r,color,width] of [[109,'#f7ffa3',1],[110,'#d5f40350',4],[111,'#e6fa2720',9],[116,'#eeff9550',.7]]) {
        ctx.beginPath();
        ctx.arc(0,0,r,0,tau);
        ctx.lineWidth=width;
        ctx.strokeStyle=tint(color);
        ctx.stroke();
    }
    disc(true);
    ctx.globalAlpha=1;
    for (const [x,y] of [[-161,2],[149,1]]) {
        glow(x,y,105,[[0,tint('#fcffb295')],[.1,tint('#efff4925')],[.53,tint('#b2dc3508')],[1,'#0000']]);
        ctx.strokeStyle=tint('#f3ffc595');
        ctx.lineWidth=.6;
        line(x-56,y,x+56,y);
    }
    ctx.restore();
    // Let the lens sweep under the readout, leaving the digits in shadow.
    ctx.save();
    ctx.scale(1,.81);
    glow(0,0,122,[[0,'#080b0b'],[.54,'#080b0b'],[.79,'#080b0bc0'],[1,'#080b0b00']]);
    ctx.restore();
}
