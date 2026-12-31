'use strict';

// The fan, heatsink and PCB are reusable vector symbols. Only the board order,
// device numbers and illuminated capacity strips come from the deployment.
const hardware = (() => {
    const repeat = (n, draw) => Array.from({length:n}, (_, i) => draw(i));
    const colors = ['#e2ff21','#65eeed','#ffad7a','#bbaaff'];
    const symbols = html`<defs>
        <linearGradient id="ae-shell" x2="0.95" y2="0.8">
            <stop stop-color="#edf5f4"/><stop offset=".18" stop-color="#a4b9c2"/>
            <stop offset=".5" stop-color="#334152"/><stop offset=".79" stop-color="#b2c3cc"/>
            <stop offset="1" stop-color="#45606e"/>
        </linearGradient>
        <linearGradient id="ae-blade" x2=".25" y2="1">
            <stop stop-color="#ccdce3"/><stop offset=".35" stop-color="#567686"/>
            <stop offset="1" stop-color="#151f2a"/>
        </linearGradient>
        <linearGradient id="ae-bezel" x2=".3" y2=".9">
            <stop stop-color="#597283"/><stop offset=".5" stop-color="#19242d"/>
            <stop offset="1" stop-color="#3f565e"/>
        </linearGradient>
        <radialGradient id="ae-well">
            <stop stop-color="#a5dad1"/><stop offset=".6" stop-color="#0e1518"/>
            <stop offset="1" stop-color="#050b10"/>
        </radialGradient>
        <g id="ae-fan">
            <circle r="48" fill="url(#ae-shell)" stroke="#b5c4f8" stroke-width=".8"/>
            <circle r="45" fill="url(#ae-well)" stroke="#0d1839" stroke-width="2"/>
            <circle r="42" fill="none" stroke="#7890b7" stroke-width="3" stroke-dasharray=".7 2"/>
            ${repeat(13, i => html`<path transform="rotate(${i * 360/13})"
                d="M-4-9Q-21-18-13-39Q-9-42 3-41Q-6-25 2-9Z"
                fill="url(#ae-blade)" stroke="#95abbd" stroke-width=".55"/>`)}
            <circle r="12.5" fill="url(#ae-bezel)" stroke="#b4d8ff" stroke-width="1.4"/>
            <use href="#brand" x="-9" y="-9" width="18" height="18"/>
            <circle r="49.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-dasharray="72 5 26 53"/>
        </g>
        <g id="ae-cooler">
            <path d="M0 0h250v110H0Z" fill="url(#ae-shell)" stroke="#aec9ff" stroke-width="1.6"/>
            <path d="M2 2h210l36 31v75H37L2 78Z" fill="url(#ae-bezel)" stroke="#1d2832"/>
            <path d="M89 1h32l46 108h-32Z" fill="#111e26"/>
            <path d="m92 1 45 108m-37-108 45 108m-37-108 45 108m-37-108 45 108"
                stroke="#647db1" stroke-width="1.5"/>
            <path d="M4 73V5h21M246 37v68h-21m-113-102 43 104" stroke="currentColor" fill="none" stroke-width="2"/>
            <use href="#ae-fan" x="64" y="55"/>
            <use href="#ae-fan" x="185" y="55"/>
            <path d="M224 4h20v16ZM5 90l20 15H5Z" fill="#132143"/>
            <path d="M235 7h6v5ZM9 98l5 4H9Z" fill="currentColor"/>
            ${[9,241].map(x => [10,100].map(y => html`<circle cx="${x}" cy="${y}" r="2.4" fill="#0c1635" stroke="#8ca6d2"/>`))}
        </g>
        <g id="ae-body">
            <path d="M0 116 215 15l97 47-215 101Z" fill="#0d142d" stroke="currentColor"/>
            <g transform="matrix(.88 .43 0 1 0 116)">
                <path d="M0 0h110v27H0Z" fill="url(#ae-bezel)" stroke="#9eb4e2"/>
                <path d="M4 5h101v16H4Z" fill="#0b1219"/>
                ${repeat(17, i => html`<path d="M${10+i*5.6} 7l-4 11" stroke="#6c87b9" stroke-width="2.1"/>`)}
            </g>
            <g transform="matrix(.86 -.405 0 1 97 163)">
                <path d="M0 0h250v27H0Z" fill="#14202b" stroke="#7998d0"/>
                <path d="M4 22h241M4 3h241" stroke="#536890"/>
                <path d="M0 25h250" stroke="currentColor" opacity=".7"/>
                <path d="M78 18h160" stroke="#465784" stroke-width="3"/>
                ${repeat(52, i => html`<path d="M${78+i*3.1} 5v8" stroke="#8294a4" stroke-width="1.3"/>`)}
                <path d="M9 7h3v10H9zm6 0h3v10h-3z" fill="currentColor"/>
            </g>
        </g>
        <g id="ae-slot">
            <use href="#ae-body"/>
            <use href="#ae-cooler" transform="matrix(.86 -.405 .88 .43 0 116)"/>
        </g>
        <g id="ae-triple">
            <use href="#ae-body"/>
            <g transform="matrix(.86 -.405 .88 .43 0 116)">
                <path d="M0 5 6 0h238l6 5v99l-6 6H6l-6-6Z" fill="url(#ae-shell)" stroke="#dcf1f3" stroke-width="1.6"/>
                <path d="M2 35 35 5h178l35 28v43l-35 29H37L2 74Z" fill="#132124" stroke="#e9f8ff"/>
                <path d="M5 4h22L5 21zm240 0h-22l22 17zM5 106h22L5 89zm240 0h-22l22-17Z" fill="#344148"/>
                ${[84,166].map(x => html`<g transform="translate(${x} 55)">
                    <path d="M-30-52h60L2 0l28 52h-60L-2 0Z" fill="url(#ae-shell)"/>
                    <path d="M-16-50h32M-16 50h32" stroke="#baced8" stroke-width="4" stroke-dasharray="1 3"/>
                    <path d="M-7-45H7M-7 45H7" stroke="currentColor" stroke-width="3.5"/>
                </g>`)}
                ${[44,125,206].map(x => html`<use href="#ae-fan" transform="translate(${x} 55) scale(.8)"/>`)}
                <path d="M31 3h36m114 0h36m-186 104h36m114 0h36" stroke="currentColor" stroke-width="3"/>
            </g>
        </g>
        <g id="ae-sxm">
            <use href="#ae-body"/>
            <g transform="matrix(.86 -.405 .88 .43 0 116)">
                <rect width="250" height="110" fill="#1e4143" stroke="#9dc3bb" stroke-width="2"/>
                <path d="M6 6h238v98H6Z" fill="#172b31" stroke="#8faa96"/>
                ${[1,-1].map(sign => html`<g transform="translate(125 55) scale(${sign} 1)">
                    ${repeat(8,j => html`<path d="M28 ${-25+j*7}h23l15-15h38" stroke="#95b89c" fill="none"/>`)}
                    <path d="M8-48h76M8 48h76" stroke="#ffd582" stroke-width="5" stroke-dasharray="2 2"/>
                    ${repeat(5,j => html`<rect x="69" y="${-42+j*17}" width="20" height="14" fill="#14202b" stroke="#84959e"/>`)}
                    ${repeat(6,j => html`<rect x="95" y="${-36+j*12}" width="13" height="8" fill="url(#ae-shell)" stroke="#d2e7df"/>`)}
                    <path d="M117-41v82" stroke="#d2dcd5" stroke-width="5" stroke-dasharray="2 3"/>
                    <circle cx="112" cy="-45" r="4" fill="#102024" stroke="#f1c67e" stroke-width="2"/>
                    <circle cx="112" cy="45" r="4" fill="#102024" stroke="#f1c67e" stroke-width="2"/>
                </g>`)}
                <rect x="67" y="13" width="116" height="84" rx="3" fill="url(#ae-shell)" stroke="#d2e7df" stroke-width="2"/>
                <rect x="72" y="18" width="106" height="74" fill="#0c1c25" stroke="#455853"/>
                <rect x="100" y="27" width="50" height="56" fill="url(#ae-bus)" stroke="currentColor" stroke-width="2"/>
                <use href="#brand" x="107" y="39" width="36" height="32"/>
                ${[77,155].map(x => [23,57].map(y => html`<rect x="${x}" y="${y}" width="18" height="29" fill="#36444b" stroke="#84a5ac"/>`))}
            </g>
        </g>

        <g id="ae-socket" transform="matrix(.86 -.405 .88 .43 0 116)">
            <rect x="-14" y="-9" width="278" height="132" rx="6" fill="#16262c" stroke="#5a7982"/>
            ${repeat(7, i => html`<path d="M-44 ${16+9*i}h78l23 23h128l32-32h90" fill="none"
                stroke="#74c4bb" opacity=".55" stroke-width=".8"/>`)}
            <rect x="75" y="7" width="100" height="98" rx="3" stroke="#88b3ef" fill="#1c3363"/>
            ${repeat(4, k => html`<path transform="rotate(${90*k} 125 55)" d="M86 9h78"
                stroke="#99cfff" stroke-width="14" stroke-dasharray="2 3"/>`)}
            <rect x="87" y="17" width="76" height="76" rx="5" fill="url(#ae-shell)"/>
            <rect x="90" y="20" width="70" height="70" rx="4" fill="#102222"/>
            <use href="#brand" x="100" y="30" width="50" height="50" color="#8df9fa"/>
        </g>

        <linearGradient id="ae-bus" x2=".65" y2=".85">
            <stop stop-color="#b1d9dc"/><stop offset=".3" stop-color="#405b62"/>
            <stop offset=".75" stop-color="#0c181e"/><stop offset="1" stop-color="#6b8394"/>
        </linearGradient>
        <g id="ae-dimm">
            <path d="M-63-8H64V8H-63Z" fill="#123637" stroke="#91cfc3"/>
            <path d="M-60 7H60" stroke="#e6c07a" stroke-width="2" stroke-dasharray="1.4 .8"/>
            ${repeat(10,i => html`<rect x="${-59+i*12}" y="-5" width="10" height="9" fill="#0e161c" stroke="#68828a" stroke-width=".6"/>`)}
            <path d="M-63 7v-12h5M63 7v-12h-5" fill="none" stroke="#d7efa9" stroke-width="1.6"/>
        </g>
        <g id="ae-processor">
            <g transform="matrix(.84 -.4 .84 .4 105 137)">
                <rect x="-57" y="-65" width="119" height="132" rx="6" fill="#0f2225" stroke="#4d8b87" stroke-width="2"/>
                <rect x="-57" y="-71" width="119" height="132" rx="6" fill="#173235" stroke="#87b8b5" stroke-width="1"/>
                ${repeat(4,i => html`<g transform="rotate(${90*i})">
                    ${repeat(6,j => html`<path d="M${-27+9*j} -26v-14l9-9v-32h7" stroke="#6cb3a7" fill="none" stroke-width=".8"/>`)}
                    <path d="M-41-53h82" stroke="#8daaa5" stroke-width="6" stroke-dasharray="2 2"/>
                    <path d="M-37-43H37" stroke="#202f32" stroke-width="9" stroke-dasharray="10 4"/>
                    <circle cx="-49" cy="49" r="3" stroke="#72aba0" fill="#142328"/>
                </g>`)}
                <rect x="-32" y="-32" width="64" height="64" rx="3" fill="#0d191e" stroke="#a3d4bf"/>
                ${repeat(10,i => html`<path d="M-28 ${-28+6*i}h56" stroke="#bfd8a2" stroke-width="2" stroke-dasharray="2 4"/>`)}
            </g>
            ${repeat(5,i => html`<path d="M${59+i*23} 84v48" stroke="currentColor" stroke-dasharray="2 4" opacity=".75"/>`)}
            <path d="M25 75v12l80 38 80-38V75Z" fill="url(#ae-bus)" stroke="#a3d7cf"/>
            <path d="M25 81l80 38 80-38" fill="none" stroke="currentColor" stroke-width="2.2"/>
            <g transform="matrix(.84 -.4 .84 .4 105 75)">
                <rect x="-47" y="-47" width="94" height="94" fill="url(#ae-bus)" stroke="#d9f6ee" stroke-width="2"/>
                ${repeat(4,i => html`<path transform="rotate(${90*i})" d="M-38-40h76" stroke="#cbe6e4" stroke-width="7" stroke-dasharray="2 2"/>`)}
                <rect x="-34" y="-34" width="68" height="68" fill="#0a1c21" stroke="currentColor"/>
                <path d="M-23-30h46M-23 30h46" stroke="#668078" stroke-dasharray="4 2"/>
                <use href="#brand" x="-26" y="-26" width="52" height="52"/>
            </g>
            <g transform="matrix(.94 .45 0 1 73 171)">
                <use href="#ae-dimm" x="-10" y="16"/>
                <use href="#ae-dimm" x="-3" y="5"/>
                <use href="#ae-dimm" x="4" y="-6"/>
            </g>
        </g>
    </defs>`;
    // Keep a single symbol library even when a hidden workspace retains its diagram.
    el('hardware-symbols').innerHTML = escaped(symbols);

    function face(d) {
        if (/SXM/i.test(d.name)) return '#ae-sxm';
        return /4080|4090/.test(d.name) ? '#ae-triple' : '#ae-slot';
    }
    function device(d) {
        return html`<svg viewBox="-12 -2 339 218" class="module" aria-hidden="true">
            <g fill="none" stroke="currentColor" stroke-width="1.2">
                <path d="M-8 119 212 14l110 53v33L102 205-8 152Z" opacity=".33"/>
                <path d="M8 148l90 44L300 97" stroke-width="3"/>
                <path d="M13 156l80 39m21-2 64-30" opacity=".7" stroke-dasharray="3 4"/>
            </g>
            <use href="${face(d)}"/>
            <g transform="matrix(.86 -.405 0 1 97 163)" fill="currentColor">
                <text x="25" y="17" font-family="Consolas,monospace" font-size="14" font-weight="bold">GPU ${d.gpu}</text>
                <path d="M6 14h12" stroke="currentColor" stroke-width="3"/>
            </g>
        </svg>`;
    }

    function graphic(boards) {
        const slots = boards.slice(0,4);
        return html`<svg class="board" viewBox="0 0 360 248" aria-hidden="true" focusable="false">
            <g transform="translate(24 0)">
                <g stroke="#86b9fe" stroke-width=".85" fill="none" opacity=".52">
                    ${repeat(6,i => html`<path transform="translate(0 ${i*5})"
                        d="M-70 120h56l122-58h62M142 180h34l125-59h87"/>`)}
                    <path d="M6 113V68l116-55h51m89 165-80 38H73" stroke-dasharray="4 4"/>
                </g>
                <g fill="#76eaef"><circle cx="6" cy="68" r="2.3"/><circle cx="173" cy="13" r="2.3"/>
                    <circle cx="73" cy="216" r="2.3"/></g>
                <use href="#ae-socket" y="${slots.length ? 34+slots.length*10 : 40}"/>
                ${slots.map(({gpu,percent}, i) => html`<g color="${colors[i]}" transform="translate(0 ${29-slots.length*8+i*18})">
                    <use href="#ae-slot"/>
                    <g transform="matrix(.86 -.405 0 1 97 163)" fill="currentColor">
                        <text x="25" y="17" font-family="Consolas,monospace" font-size="13" font-weight="bold">GPU ${gpu}</text>
                        <path d="M78 18h${1.6*percent}" stroke="currentColor" stroke-width="3"/>
                    </g>
                </g>`).reverse()}
            </g>
        </svg>`;
    }

    const helpers = h => [{gpu:h.gpu,begin:0,end:h.layers,bytes:h.bytes},...(h.following || [])];
    function stages(plan) {
        const h = plan.prefill_helper;
        return [...(plan.stages || []), ...(h ? helpers(h) : [])];
    }

    // Stage ends are exclusive. Mirrored layers have one owner per phase.
    function prefillStages(plan) {
        const {stages, flash_prefill_split:cut} = plan;
        return cut && stages.length === 2
            ? [{...stages[0],end:cut},{...stages[1],begin:cut}]
            : stages;
    }

    function budget(config, devices, plan) {
        const placed = plan ? stages(plan) : [];
        return graphic(config.gpus.map(g => {
            const bytes = g.vram_mib * 2**20;
            const stage = placed.find(s => s.gpu === g.gpu);
            const card = devices.find(d => d.gpu === g.gpu);
            return {gpu:g.gpu, percent:plan ? pct(stage?.bytes,bytes) : pct(bytes,card?.vram_bytes)};
        }));
    }
    function replay(plan) {
        return graphic(stages(plan).map(s => ({gpu:s.gpu, percent:pct(s.bytes,plan.vram_bytes)})));
    }
    return {graphic,budget,replay,colors,device,stages,prefillStages,helpers};
})();
