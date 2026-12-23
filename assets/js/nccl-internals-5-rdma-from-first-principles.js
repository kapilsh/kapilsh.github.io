/* NCCL Internals - 5: RDMA from First Principles
 * Figures, calculators and puzzles for _posts/2027-01-04-nccl-internals-5-rdma-from-first-principles.md.
 * Each block below fills one container of the post. */
(function () {
  'use strict';

  var $ = function (i) {
    return document.getElementById(i);
  };

  function out(el, items) {
    el.innerHTML = items
      .map(function (o) {
        return (
          '<div class="o ' +
          (o[3] || '') +
          '"><span class="k">' +
          o[0] +
          '</span><span class="v">' +
          o[1] +
          '</span><span class="r">' +
          o[2] +
          '</span></div>'
        );
      })
      .join('');
  }
  function seg(el, opts, cur, cb) {
    el.className = 'chips';
    opts.forEach(function (o) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip';
      b.textContent = o[0];
      b.setAttribute('aria-pressed', String(o[1] === cur));
      b.onclick = function () {
        [].forEach.call(el.children, function (c) {
          c.setAttribute('aria-pressed', 'false');
        });
        b.setAttribute('aria-pressed', 'true');
        cb(o[1]);
      };
      el.appendChild(b);
    });
  }
  function bytes(b) {
    var u = ['B', 'KB', 'MB', 'GB', 'TB'],
      i = 0;
    while (b >= 1024 && i < 4) {
      b /= 1024;
      i++;
    }
    return (b >= 100 || b === Math.round(b) ? Math.round(b) : b.toFixed(1)) + ' ' + u[i];
  }
  function sig(x) {
    return x >= 100
      ? Math.round(x).toLocaleString('en-US')
      : x >= 10
        ? x.toFixed(1)
        : x >= 1
          ? x.toFixed(2)
          : x.toPrecision(2);
  }

  /* MTT size */
  (function () {
    var pg = 4096;
    function r() {
      var g = Math.pow(2, +$('mG').value),
        n = (g * 1073741824) / pg,
        t = n * 8;
      $('mGv').textContent = g + ' GB';
      out($('mOut'), [
        ['PAGES', Math.round(n).toLocaleString('en-US'), 'one MTT entry each'],
        ['MTT SIZE', bytes(t), '8 bytes for each entry', t > 2097152 ? 'hst' : 'dst'],
        [
          'COMPARE',
          t > 2097152 ? 'larger than 2 MB' : 'smaller than 2 MB',
          'approximate on-chip memory of ConnectX-5',
        ],
      ]);
    }
    seg(
      $('mP'),
      [
        ['4 KB', 4096],
        ['64 KB', 65536],
        ['2 MB', 2097152],
      ],
      4096,
      function (v) {
        pg = v;
        r();
      },
    );
    $('mG').oninput = r;
    r();
  })();

  /* life of one write */
  (function () {
    var L = {
        cpu: [20, 30, 120, 70, 'hst', 'CPU', 'driver'],
        hm: [190, 30, 130, 70, 'hst', 'Host mem', ''],
        gpu: [20, 240, 120, 70, 'acc', 'GPU', 'kernel'],
        gm: [190, 240, 130, 70, 'acc', 'GPU mem', ''],
        nic: [370, 130, 90, 80, 'dst', 'NIC A', ''],
      },
      N = {};
    Object.keys(L).forEach(function (k) {
      var b = L[k];
      N[k] = b.slice();
      N['r' + k] = [970 - b[0] - b[2], b[1], b[2], b[3], b[4], b[5] === 'NIC A' ? 'NIC B' : b[5], b[6]];
    });
    var E = {
      cpu_hm: [140, 62, 188, 62],
      cpu_nic: [140, 94, 368, 152],
      hm_nic: [322, 78, 388, 128],
      gpu_gm: [140, 282, 188, 282],
      gpu_nic: [140, 244, 368, 186],
      gm_nic: [322, 262, 388, 212],
      gpu_hm: [90, 238, 200, 102],
      nic_rnic: [460, 170, 508, 170],
      cpu_gpu: [50, 102, 50, 238],
    };
    Object.keys(E).forEach(function (k) {
      if (k === 'nic_rnic') return;
      var p = k.split('_'),
        e = E[k];
      E['r' + p[0] + '_r' + p[1]] = [970 - e[0], e[1], 970 - e[2], e[3]];
    });
    var S = {
      cpu: [
        [
          'A',
          'cpu>hm',
          'h',
          'Write the WQE and the doorbell record',
          'The CPU writes 64 bytes to the SQ ring. Then it executes a barrier and writes the new producer index to the doorbell record.',
          'Local memory writes. No PCIe transaction.',
        ],
        [
          '',
          'cpu>nic',
          'h',
          'Ring the doorbell',
          'The CPU writes 8 bytes to the UAR page of the NIC. This is an MMIO store.',
          '1 posted PCIe write.',
        ],
        [
          '',
          'hm>nic',
          'c',
          'Read the WQE',
          'The NIC finds the QP context. Then it reads the new WQE from host memory.',
          '1 PCIe round trip. BlueFlame removes it.',
        ],
        [
          '',
          'gm>nic',
          'a',
          'Read the payload',
          'The NIC checks the lkey, translates the address, and reads GPU memory through BAR1.',
          '1 or more PCIe round trips in parallel. Inline data removes them.',
        ],
        [
          '',
          'nic>rnic',
          'c',
          'Send the packets',
          'The NIC makes one packet for each MTU and adds a PSN to each. It keeps the state for a retry.',
          'Serialization, plus switch and cable delay.',
        ],
        [
          '',
          'rnic>rgm',
          'a',
          'Place the data',
          'The remote NIC checks the PSN, the rkey, the range, and the rights. Then it writes to GPU memory. No remote software takes part.',
          'Posted PCIe writes.',
        ],
        [
          '',
          'rnic>nic',
          'd',
          'Send the ACK',
          'The remote NIC confirms the last PSN. One ACK can confirm many packets.',
          'One trip on the wire. The PCIe writes in step 6 can still be in flight.',
        ],
        [
          '',
          'nic>hm',
          'd',
          'Write the CQE',
          'The local NIC writes a 64-byte CQE to host memory.',
          '1 posted PCIe write.',
        ],
        [
          '',
          'hm>cpu',
          'h',
          'Poll the CQ',
          'The CPU sees the new owner bit, executes a barrier, and reads the status. The source buffer is free.',
          'Local memory read.',
        ],
        [
          '',
          'rnic>rhm',
          'd',
          'Notify the receiver',
          'A plain write tells the receiver nothing. Here, the sender used a write with immediate, and the receiver gets a CQE in host memory.',
          '1 posted PCIe write. It uses one receive WQE.',
        ],
        [
          '',
          'rcpu>rgpu',
          'h',
          'Flush, then start the kernel',
          'The remote CPU polls its CQ. On older GPUs, it does a flush read. Then it starts the kernel that uses the data.',
          'The kernel launch is several microseconds. This is the part that IBGDA removes.',
        ],
      ],
      gda: [
        [
          '',
          'gpu>gm',
          'a',
          'Write the payload and the WQEs',
          'GPU threads write the payload and execute a release fence with system scope. They reserve SQ slots, and write one WRITE and one FETCH-ADD.',
          'GPU memory operations. No PCIe transaction.',
        ],
        [
          '',
          'gpu>gm',
          'a',
          'Mark ready, write the record',
          'Each thread waits for its turn and increases the ready index. One thread writes the doorbell record.',
          'GPU atomics.',
        ],
        [
          '',
          'gpu>nic',
          'a',
          'Ring the doorbell from the GPU',
          'A GPU store goes to the UAR page, which is mapped into the GPU address space. No CPU takes part.',
          '1 posted PCIe write, peer-to-peer.',
        ],
        [
          '',
          'gm>nic',
          'c',
          'Read the WQEs',
          'The NIC reads the new WQEs from GPU memory. One read can get many WQEs.',
          '1 PCIe round trip, peer-to-peer.',
        ],
        [
          '',
          'gm>nic',
          'a',
          'Read the payload',
          'This step is the same as with CPU control.',
          'PCIe reads in parallel.',
        ],
        [
          '',
          'nic>rnic',
          'c',
          'Send the packets',
          'The write goes first. The fetch-add comes after it on the same QP.',
          'Serialization, plus switch and cable delay.',
        ],
        [
          '',
          'rnic>rgm',
          'a',
          'Place the data, then add',
          'The remote NIC writes the payload and then does the fetch-add on a counter in GPU memory. RC keeps this order.',
          'PCIe writes, then an atomic by the NIC.',
        ],
        [
          '',
          'rnic>nic',
          'd',
          'Send the ACK and the old value',
          'The reply to the fetch-add contains the old value of the counter. It also confirms the write.',
          'One trip on the wire.',
        ],
        [
          '',
          'nic>gm',
          'd',
          'Write the CQE to GPU memory',
          'The CQ ring is in GPU memory, so the kernel polls local memory.',
          '1 posted PCIe write, peer-to-peer.',
        ],
        [
          '',
          'gm>gpu',
          'a',
          'Poll the CQ in the kernel',
          'A thread polls for the owner bit. Then the SQ slots and the source buffer are free.',
          'Local GPU memory reads.',
        ],
        [
          '',
          'rgm>rgpu',
          'a',
          'The remote kernel sees the counter',
          'A running kernel polls the counter. Then it executes an acquire fence with system scope and reads the payload.',
          'No kernel launch and no CPU. Before Hopper, a dump WQE is also necessary.',
        ],
      ],
      proxy: [
        [
          '',
          'gpu>gm',
          'a',
          'Write the payload',
          'GPU threads write the payload and execute a release fence with system scope.',
          'GPU memory operations.',
        ],
        [
          '',
          'gpu>hm',
          'a',
          'Push a command',
          'A thread reserves a FIFO slot and writes a 16-byte command to host memory with one store.',
          '1 posted PCIe write. No read if the tail cache shows free slots.',
        ],
        [
          '',
          'hm>cpu',
          'h',
          'The proxy finds the command',
          'The proxy thread polls the parity bit of the next slot.',
          'Local host memory read.',
        ],
        [
          '',
          'cpu>hm',
          'h',
          'Make the WQEs',
          'The proxy changes the offsets into addresses and keys. It makes a list of WQEs from all commands that it found.',
          'Local memory writes. One list can have 32 WQEs.',
        ],
        [
          '',
          'cpu>nic',
          'h',
          'Ring one doorbell for the batch',
          'The CPU rings the doorbell one time for the full list.',
          '1 posted PCIe write for many commands.',
        ],
        [
          '',
          'hm>nic',
          'c',
          'Read the WQEs',
          'The NIC reads the WQEs from host memory.',
          '1 PCIe round trip for many WQEs.',
        ],
        [
          '',
          'gm>nic',
          'a',
          'Read the payload',
          'The payload does not go through the CPU. It goes directly from GPU memory to the NIC.',
          'PCIe reads, peer-to-peer.',
        ],
        [
          '',
          'nic>rnic',
          'c',
          'Send the packets',
          'This step is the same as in the other modes. On a network without order, the proxy adds a sequence number.',
          'Serialization, plus switch and cable delay.',
        ],
        [
          '',
          'rnic>rgm',
          'a',
          'Place the data and the signal',
          'On RC, the remote NIC does the write and then the fetch-add. On SRD, the remote proxy applies the signal after it counts the writes.',
          'Posted PCIe writes.',
        ],
        [
          '',
          'nic>hm',
          'd',
          'Write the CQE',
          'The CQ is in host memory. The proxy polls it, and tells the GPU if the kernel needs local completion.',
          '1 posted PCIe write for each signaled WQE.',
        ],
        [
          '',
          'rgm>rgpu',
          'a',
          'The remote kernel sees the counter',
          'The receiver side is the same as with IBGDA.',
          'No kernel launch.',
        ],
      ],
    };
    var mode = 'cpu',
      i = 0,
      svg = $('flowSvg');
    function box(k, hot) {
      var b = N[k];
      return (
        '<g class="' +
        (hot ? 'hot' : 'dim') +
        '"><rect x="' +
        b[0] +
        '" y="' +
        b[1] +
        '" width="' +
        b[2] +
        '" height="' +
        b[3] +
        '" rx="6" class="' +
        b[4] +
        '"/><text x="' +
        (b[0] + 10) +
        '" y="' +
        (b[1] + 22) +
        '" class="tb">' +
        b[5] +
        '</text></g>'
      );
    }
    function draw() {
      var st = S[mode],
        s = st[i],
        p = s[1].split('>'),
        k = p.join('_'),
        e = E[k] || E[p[1] + '_' + p[0]].slice();
      if (!E[k]) e = [e[2], e[3], e[0], e[1]];
      var m = { a: 'ara', h: 'arh', c: 'arc', d: 'ard' }[s[2]],
        h =
          '<text x="20" y="18" class="lane">NODE A (SENDER)</text><text x="650" y="18" class="lane">NODE B (RECEIVER)</text><line x1="485" y1="30" x2="485" y2="140" class="rule"/><line x1="485" y1="200" x2="485" y2="312" class="rule"/>';
      Object.keys(N).forEach(function (n) {
        h += box(n, p.indexOf(n) >= 0);
      });
      h +=
        '<line x1="' +
        e[0] +
        '" y1="' +
        e[1] +
        '" x2="' +
        e[2] +
        '" y2="' +
        e[3] +
        '" class="e ' +
        s[2] +
        '" style="stroke-width:3" marker-end="url(#' +
        m +
        ')"/>';
      st.forEach(function (q, j) {
        var x = 20 + j * 84;
        h +=
          '<g style="cursor:pointer" data-j="' +
          j +
          '"><rect x="' +
          x +
          '" y="328" width="78" height="14" rx="3" class="' +
          (j === i ? 'acc' : j < i ? 'bx2' : 'bx') +
          '"/><text x="' +
          (x + 39) +
          '" y="339" text-anchor="middle" class="ts">' +
          (j + 1) +
          '</text></g>';
      });
      svg.innerHTML = h;
      svg.querySelectorAll('[data-j]').forEach(function (g) {
        g.onclick = function () {
          i = +g.dataset.j;
          draw();
        };
      });
      $('flowDesc').innerHTML =
        '<div><b>' +
        (i + 1) +
        '. ' +
        s[3] +
        '.</b> ' +
        s[4] +
        '</div><div class="cost">Cost: ' +
        s[5] +
        '</div>';
      $('fCount').textContent = 'Step ' + (i + 1) + ' of ' + st.length;
      $('fPrev').disabled = i === 0;
      $('fNext').disabled = i === st.length - 1;
    }
    $('fPrev').onclick = function () {
      i--;
      draw();
    };
    $('fNext').onclick = function () {
      i++;
      draw();
    };
    document.querySelectorAll('#flow [data-m]').forEach(function (b) {
      b.onclick = function () {
        mode = b.dataset.m;
        i = 0;
        document.querySelectorAll('#flow [data-m]').forEach(function (c) {
          c.setAttribute('aria-pressed', String(c === b));
        });
        draw();
      };
    });
    draw();
  })();

  /* performance calculator */
  (function () {
    var B = 400;
    function r() {
      var S = Math.pow(2, +$('cS').value),
        t0 = +$('cT').value,
        q = Math.pow(2, +$('cQ').value),
        G = B / 8;
      $('cSv').textContent = bytes(S);
      $('cTv').textContent = t0.toFixed(1) + ' µs';
      $('cQv').textContent = q;
      var t = t0 + S / (G * 1e3),
        one = ((S / t) * 8) / 1e3,
        bw = Math.min(B, one * q),
        need = Math.ceil(B / one);
      out($('cOut'), [
        ['TIME FOR ONE MESSAGE', sig(t) + ' µs', 'wire part: ' + sig(S / (G * 1e3)) + ' µs'],
        [
          'BANDWIDTH',
          sig(bw) + ' Gb/s',
          Math.round((bw / B) * 100) + '% of the link',
          bw / B > 0.9 ? 'dst' : bw / B < 0.5 ? 'hst' : '',
        ],
        ['HALF BANDWIDTH SIZE', bytes(t0 * G * 1e3), 't0 × B, one message in flight'],
        ['IN FLIGHT TO FILL', need.toLocaleString('en-US'), 'messages of this size'],
        ['RATE TO FILL', sig((G * 1e9) / S / 1e6) + ' M/s', 'messages each second at this size'],
      ]);
    }
    seg(
      $('cB'),
      [
        ['200 Gb/s', 200],
        ['400 Gb/s', 400],
        ['800 Gb/s', 800],
      ],
      400,
      function (v) {
        B = v;
        r();
      },
    );
    ['cS', 'cT', 'cQ'].forEach(function (k) {
      $(k).oninput = r;
    });
    r();
  })();

  /* charts */
  function chart(id, o) {
    var el = $(id),
      w = 860,
      h = 340,
      l = 56,
      r = o.right || 150,
      t = 14,
      b = 44,
      pw = w - l - r,
      ph = h - t - b,
      n = o.x.length;
    var X = function (i) {
        return l + (pw * i) / (n - 1);
      },
      Y = function (v) {
        return t + ph * (1 - v / o.max);
      },
      s = '';
    o.ticks.forEach(function (v) {
      s +=
        '<line x1="' +
        l +
        '" x2="' +
        (l + pw) +
        '" y1="' +
        Y(v) +
        '" y2="' +
        Y(v) +
        '" style="stroke:var(--line2)"/><text x="' +
        (l - 8) +
        '" y="' +
        (Y(v) + 4) +
        '" text-anchor="end">' +
        v +
        '</text>';
    });
    o.x.forEach(function (v, i) {
      s += '<text x="' + X(i) + '" y="' + (t + ph + 18) + '" text-anchor="middle">' + v + '</text>';
    });
    s += '<text x="' + (l + pw / 2) + '" y="' + (h - 6) + '" text-anchor="middle">' + o.xl + '</text>';
    if (o.ref)
      s +=
        '<line x1="' +
        l +
        '" x2="' +
        (l + pw) +
        '" y1="' +
        Y(o.ref[1]) +
        '" y2="' +
        Y(o.ref[1]) +
        '" style="stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4"/><text x="' +
        (l + 6) +
        '" y="' +
        (Y(o.ref[1]) - 6) +
        '">' +
        o.ref[0] +
        '</text>';
    o.s.forEach(function (q) {
      var c = 'var(--' + q.c + ')',
        d = q.v
          .map(function (v, i) {
            return (i ? 'L' : 'M') + X(i) + ',' + Y(v);
          })
          .join('');
      s +=
        '<path d="' +
        d +
        '" fill="none" stroke-linejoin="round" stroke-linecap="round" style="stroke:' +
        c +
        ';stroke-width:2' +
        (q.dash ? ';stroke-dasharray:6 4' : '') +
        '"/>';
      if (!q.dash)
        q.v.forEach(function (v, i) {
          s +=
            '<circle cx="' +
            X(i) +
            '" cy="' +
            Y(v) +
            '" r="4" style="fill:' +
            c +
            ';stroke:var(--paper);stroke-width:2"/>';
        });
      if (q.dl !== undefined)
        s +=
          '<text class="dl" x="' +
          (l + pw + 10) +
          '" y="' +
          (Y(q.v[n - 1]) + 4 + (q.dl || 0)) +
          '">' +
          q.n +
          '</text>';
    });
    s +=
      '<line class="ch" y1="' +
      t +
      '" y2="' +
      (t + ph) +
      '" style="stroke:var(--mute);display:none"/><rect x="' +
      (l - 20) +
      '" y="' +
      t +
      '" width="' +
      (pw + 40) +
      '" height="' +
      ph +
      '" fill="transparent" class="hit"/>';
    el.innerHTML =
      '<div class="vt">' +
      o.t +
      '</div><div class="vs">' +
      o.u +
      '</div><div class="lg">' +
      o.s
        .map(function (q) {
          return (
            '<span><i class="' +
            (q.dash ? 'ref' : '') +
            '" style="' +
            (q.dash ? '' : 'border-color:var(--' + q.c + ')') +
            '"></i>' +
            q.n +
            '</span>'
          );
        })
        .join('') +
      '</div><div class="scroll"><svg viewBox="0 0 ' +
      w +
      ' ' +
      h +
      '" role="img" aria-label="' +
      o.t +
      '">' +
      s +
      '</svg></div><div class="tip"></div><details><summary>Show the data as a table</summary><div class="tbl"><table><thead><tr><th>' +
      o.xl +
      '</th>' +
      o.s
        .map(function (q) {
          return '<th>' + q.n + '</th>';
        })
        .join('') +
      '</tr></thead><tbody>' +
      o.x
        .map(function (v, i) {
          return (
            '<tr><td>' +
            v +
            '</td>' +
            o.s
              .map(function (q) {
                return '<td>' + q.v[i] + '</td>';
              })
              .join('') +
            '</tr>'
          );
        })
        .join('') +
      '</tbody></table></div></details>';
    var svg = el.querySelector('svg'),
      tip = el.querySelector('.tip'),
      ch = el.querySelector('.ch'),
      hit = el.querySelector('.hit');
    hit.addEventListener('pointermove', function (e) {
      var R = svg.getBoundingClientRect(),
        P = el.getBoundingClientRect(),
        x = ((e.clientX - R.left) * w) / R.width,
        i = Math.max(0, Math.min(n - 1, Math.round(((x - l) / pw) * (n - 1))));
      ch.style.display = '';
      ch.setAttribute('x1', X(i));
      ch.setAttribute('x2', X(i));
      tip.innerHTML =
        '<div><span>' +
        o.x[i] +
        (o.xu || '') +
        '</span></div>' +
        o.s
          .slice()
          .sort(function (a, b) {
            return b.v[i] - a.v[i];
          })
          .map(function (q) {
            return (
              '<div><span><i style="border-color:' +
              (q.dash ? 'var(--ink2)' : 'var(--' + q.c + ')') +
              '"></i>' +
              q.n +
              '</span><b>' +
              q.v[i] +
              '</b></div>'
            );
          })
          .join('');
      tip.style.display = 'block';
      var px = e.clientX - P.left;
      tip.style.left = (px > P.width / 2 ? px - tip.offsetWidth - 16 : px + 16) + 'px';
      tip.style.top = e.clientY - P.top - 20 + 'px';
    });
    hit.addEventListener('pointerleave', function () {
      tip.style.display = 'none';
      ch.style.display = 'none';
    });
  }
  var sz = [4096, 16384, 65536, 262144, 1048576, 4194304, 16777216];
  chart('bwChart', {
    t: 'Bandwidth with one write in flight',
    u: 'Gb/s, GPU memory to GPU memory, GH200 and ConnectX-7 400 Gb/s. Data: UCCL DistML [D1, D2]. Model: t0 = 3.37 µs, B = 388 Gb/s.',
    xl: 'Message size',
    max: 400,
    ticks: [0, 100, 200, 300, 400],
    right: 24,
    x: ['4 KiB', '16 KiB', '64 KiB', '256 KiB', '1 MiB', '4 MiB', '16 MiB'],
    s: [
      { n: 'Direct from the GPU', c: 's1', v: [4.31, 16.04, 53.11, 143.7, 270.68, 352.36, 382.27] },
      { n: 'CPU verbs', c: 's2', v: [8.96, 29.59, 96.67, 158.95, 299.52, 368.26, 385.95] },
      { n: 'KIWI proxy', c: 's3', v: [6.72, 24.41, 80.41, 167.87, 290.62, 360.97, 384.58] },
      { n: 'UCCL-EP proxy', c: 's4', v: [5.35, 20.02, 66.8, 153.85, 280.53, 357.54, 383.68] },
      {
        n: 'Model',
        c: 'ink2',
        dash: 1,
        v: sz.map(function (S) {
          return +((S * 8) / (3370 + (S * 8) / 388)).toFixed(1);
        }),
      },
    ],
  });

  /* quiz */

  /* Puzzles */
  const PUZZLES = [
    {
      id: 'r1',
      kind: 'mc',
      answer: '2',
      q: 'GPU 0 must use NIC 1, as in the figure. Which path name does NCCL give to this pair?',
      fig: '<svg aria-label="Figure for puzzle 1" role="img" viewBox="0 0 960 220"><rect class="hst" height="50" rx="6" width="240" x="360" y="14"/><text class="tb th" x="370" y="32">CPU 0</text><text class="ti" x="370" y="48">root complex</text><rect class="bx2" height="40" rx="6" width="180" x="140" y="100"/><text class="tb" x="150" y="118">PCIe switch A</text><rect class="bx2" height="40" rx="6" width="180" x="640" y="100"/><text class="tb" x="650" y="118">PCIe switch B</text><rect class="acc" height="40" rx="6" width="110" x="100" y="170"/><text class="tb ta" x="110" y="188">GPU 0</text><rect class="dst" height="40" rx="6" width="110" x="250" y="170"/><text class="tb td" x="260" y="188">NIC 0</text><rect class="acc" height="40" rx="6" width="110" x="600" y="170"/><text class="tb ta" x="610" y="188">GPU 1</text><rect class="dst" height="40" rx="6" width="110" x="750" y="170"/><text class="tb td" x="760" y="188">NIC 1</text><line class="e" x1="230" x2="420" y1="100" y2="64"/><line class="e" x1="730" x2="540" y1="100" y2="64"/><line class="e" x1="155" x2="200" y1="170" y2="140"/><line class="e" x1="305" x2="260" y1="170" y2="140"/><line class="e" x1="655" x2="700" y1="170" y2="140"/><line class="e" x1="805" x2="760" y1="170" y2="140"/></svg>',
      options: ['PXB', 'PIX', 'PHB', 'SYS'],
      read: 'Read: <a href="#node">The server node: where the NIC sits</a>',
      why: '<p>The path goes up through the root complex of one CPU and down again. It does not cross the link between sockets, so it is not SYS. A path with switches only is PIX or PXB.</p>',
    },
    {
      id: 'r2',
      kind: 'num',
      answer: '252',
      q: 'A 400 Gb/s NIC is in a PCIe Gen4 x16 slot. The slot gives 31.5 GB/s in one direction. What is the highest possible RDMA write rate?',
      tol: 6.0,
      unit: 'Gb/s',
      read: 'Read: <a href="#node">The server node: where the NIC sits</a>',
      why: '<p>31.5 × 8 = 252 Gb/s. The real result is a little lower, because of the PCIe headers. The link still reports 400 Gb/s.</p>',
    },
    {
      id: 'r3',
      kind: 'mc',
      answer: '1',
      q: 'A CPU rings a doorbell. Which PCIe transaction does this make?',
      options: [
        'A non-posted write that waits for a completion from the NIC',
        'A posted memory write to the BAR of the NIC',
        'An interrupt to the NIC',
        'A memory read that the NIC starts',
      ],
      read: 'Read: <a href="#pcie">PCIe: the bus below RDMA</a>',
      why: '<p>A doorbell is MMIO: the processor stores to a device address. Memory writes on PCIe are posted, so the CPU does not wait.</p>',
    },
    {
      id: 'r4',
      kind: 'mc',
      answer: '0',
      q: 'A GPU kernel waits for a flag from a remote node. Where must the flag be for the best poll latency?',
      options: [
        'In the memory of the GPU that polls',
        'In a register of the local NIC',
        'In the memory of the remote GPU',
        'In the host memory of the same node, on a huge page',
      ],
      read: 'Read: <a href="#pcie">PCIe: the bus below RDMA</a>',
      why: '<p>The NIC pushes the flag with one posted write. Then each poll is a local read. In the other locations, each poll is a PCIe or network round trip.</p>',
    },
    {
      id: 'r5',
      kind: 'mc',
      answer: '3',
      q: 'The NIC writes payload P to GPU memory. Then it sends a read R to the same GPU on the same path, without Relaxed Ordering. The data of R returns. What is certain?',
      fig: '<svg aria-label="Figure for puzzle 5" role="img" viewBox="0 0 960 150"><rect class="dst" height="80" rx="6" width="110" x="30" y="30"/><text class="tb td" x="40" y="48">NIC</text><rect class="acc" height="80" rx="6" width="130" x="800" y="30"/><text class="tb ta" x="810" y="48">GPU memory</text><line class="e a" marker-end="url(#ara)" x1="140" x2="798" y1="52" y2="52"/><text class="ts" x="400" y="44">P: MemWr 4096 B</text><line class="e c" marker-end="url(#arc)" x1="140" x2="798" y1="76" y2="76"/><text class="ts" x="410" y="70">R: MemRd 1 B</text><line class="e d" marker-end="url(#ard)" x1="800" x2="142" y1="100" y2="100"/><text class="ts" x="400" y="120">CplD: data of R</text></svg>',
      options: [
        'Only the one byte that R read is in GPU memory',
        'P is still in the PCIe switch',
        'The CQE for P is in host memory',
        'P is in GPU memory',
      ],
      read: 'Read: <a href="#order">Order, completion, and visibility on GPU memory</a>',
      why: '<p>A read request cannot pass an older posted write on the same path. Thus the reply proves that P arrived. This is the principle of the NCCL flush. It proves nothing about a different path, such as the path to host memory.</p>',
    },
    {
      id: 'r6',
      kind: 'num',
      answer: '32',
      q: 'You register 16 GB of memory with 4 KB pages. One MTT entry is 8 bytes. How large is the translation table? (Use 1 GB = 1024 MB.)',
      tol: 0.6,
      unit: 'MB',
      read: 'Read: <a href="#nic">Inside the RDMA NIC</a>',
      why: '<p>16 GB / 4 KB = 4,194,304 pages. Multiply by 8 bytes: 32 MB. This does not fit in the cache of the NIC. With 2 MB pages, the table is 64 KB.</p>',
    },
    {
      id: 'r7',
      kind: 'mc',
      answer: '1',
      q: 'Each GPU has 4,000 active RC QPs and sends 64-byte messages to random peers. The message rate is much lower than with 64 QPs. The link is almost empty. What helps most?',
      options: [
        'Increase the path MTU from 1,024 to 4,096 bytes on all switches',
        'Use fewer connections, for example DC or a two-hop plan',
        'Register the buffers with smaller pages',
        'Increase the retry count of each QP',
      ],
      read: 'Read: <a href="#nic">Inside the RDMA NIC</a>',
      why: '<p>The probable cause is a cache miss on the QPC for many messages. Fewer QPs make the working set smaller. The MTU has no effect on a 64-byte message, and smaller pages make the MTT larger.</p>',
    },
    {
      id: 'r8',
      kind: 'num',
      answer: '135',
      q: 'A NIC has a limit of 370 M messages/s and a link of 400 Gb/s. Below which message size is the message rate the limit? Ignore headers.',
      tol: 4.0,
      unit: 'bytes',
      read: 'Read: <a href="#nic">Inside the RDMA NIC</a>',
      why: '<p>400 Gb/s = 50 GB/s. 50 × 10⁹ / 370 × 10⁶ = 135 bytes.</p>',
    },
    {
      id: 'r9',
      kind: 'mc',
      answer: '2',
      q: 'In this system, the payload goes directly to the GPU by PCIe, and the CQE goes to the CPU. The CPU sees the CQE and starts a kernel through C2C. What is correct?',
      fig: '<svg aria-label="Figure for puzzle 9" role="img" viewBox="0 0 960 200"><rect class="dst" height="60" rx="6" width="140" x="30" y="70"/><text class="tb td" x="40" y="88">NIC</text><text class="ti" x="40" y="104">Data Direct</text><rect class="hst" height="60" rx="6" width="150" x="420" y="14"/><text class="tb th" x="430" y="32">CPU</text><text class="ti" x="430" y="48">CQ</text><rect class="acc" height="60" rx="6" width="150" x="420" y="126"/><text class="tb ta" x="430" y="144">GPU</text><text class="ti" x="430" y="160">payload</text><line class="e c" marker-end="url(#arc)" x1="170" x2="418" y1="86" y2="44"/><text class="ts" x="270" y="50">CQE</text><line class="e a" marker-end="url(#ara)" x1="170" x2="418" y1="114" y2="156"/><text class="ts" x="190" y="158">payload, PCIe Gen6</text><line class="e h" marker-end="url(#arh)" x1="495" x2="495" y1="74" y2="124"/><text class="ts" x="504" y="104">start, C2C</text></svg>',
      options: [
        'A flush is necessary only if the message is larger than one MTU',
        'No flush is necessary, because the GPU is newer than the Hopper generation',
        'A flush is necessary, because the two paths have no order between them',
        'No flush is necessary, because C2C is coherent',
      ],
      read: 'Read: <a href="#order">Order, completion, and visibility on GPU memory</a>',
      why: '<p>This is the exception in the NCCL source. The rule "Hopper and later need no flush" is correct only when data and control use the same path. With a Data Direct NIC on a C2C system, they do not.</p>',
    },
    {
      id: 'r10',
      kind: 'mc',
      answer: '1',
      q: '<code>ib_write_bw</code> gives 245 Gb/s on a 400 Gb/s link. Host memory and GPU memory give the same result. The result is very stable. What do you check first?',
      options: [
        'The rkey of the remote buffer',
        'The PCIe speed and width of the NIC',
        'The flush rule of the GPU',
        'The number of CTAs in the kernel',
      ],
      read: 'Read: <a href="#debug">Find the problem: from the link to the kernel</a>',
      why: '<p>245 Gb/s is near the limit of PCIe Gen4 x16 or Gen5 x8. Because host memory is also slow, the problem is not the GPU path. Look at <code>LnkSta</code>.</p>',
    },
    {
      id: 'r11',
      kind: 'mc',
      answer: '3',
      q: 'A QP can receive packets, but it cannot send requests. In which state is it?',
      options: ['RTS', 'INIT', 'RESET', 'RTR'],
      read: 'Read: <a href="#objects">Verbs objects, and what each one is in hardware</a>',
      why: '<p>RTR is "ready to receive". The server side can accept writes in this state. RTS adds the send side.</p>',
    },
    {
      id: 'r12',
      kind: 'num',
      answer: '67.1',
      q: 'The QP attribute timeout is 14. How long does the NIC wait for an ACK before the first retry?',
      tol: 1.2,
      unit: 'ms',
      read: 'Read: <a href="#objects">Verbs objects, and what each one is in hardware</a>',
      why: '<p>4.096 µs × 2¹⁴ = 4.096 × 16,384 = 67,109 µs, thus 67.1 ms. The NCCL default of 20 gives 4.3 s.</p>',
    },
    {
      id: 'r13',
      kind: 'num',
      answer: '16384',
      q: 'The figure shows an mlx5 RDMA write WQE as the NIC sees it. How many bytes does it write?',
      fig: '<svg aria-label="Figure for puzzle 13" role="img" viewBox="0 0 960 140"><text class="ti" x="30" y="30">00:  00 00 2a 08   00 04 d2 03   00 00 00 08   00 00 00 00</text><text class="ti" x="30" y="56">10:  00 00 7e 40   00 20 00 00   00 11 0a 00   00 00 00 00</text><text class="ti" x="30" y="82">20:  00 00 40 00   00 12 0b 00   00 00 7e 10   00 80 00 00</text><text class="ti" x="30" y="108">30:  00 00 00 00   00 00 00 00   00 00 00 00   00 00 00 00</text><text class="ts" x="480" y="30">ctrl</text><text class="ts" x="480" y="56">remote address, rkey</text><text class="ts" x="480" y="82">data segment</text><text class="ts" x="480" y="108">not used</text></svg>',
      tol: 0.0,
      unit: 'bytes',
      read: 'Read: <a href="#bytes">Queues, doorbells, and completions in bytes</a>',
      why: '<p>The data segment starts at 0x20. Its first 4 bytes are the byte count, big-endian: 00 00 40 00 = 0x4000 = 16,384.</p>',
    },
    {
      id: 'r14',
      kind: 'mc',
      answer: '0',
      q: 'Decode the first 8 bytes of this WQE. Which request is it?',
      fig: '<svg aria-label="Figure for puzzle 14" role="img" viewBox="0 0 960 90"><rect class="dst" height="34" rx="3" width="70" x="60" y="24"/><text class="ti" text-anchor="middle" x="95" y="45">00</text><rect class="dst" height="34" rx="3" width="70" x="134" y="24"/><text class="ti" text-anchor="middle" x="169" y="45">01</text><rect class="dst" height="34" rx="3" width="70" x="208" y="24"/><text class="ti" text-anchor="middle" x="243" y="45">2c</text><rect class="dst" height="34" rx="3" width="70" x="282" y="24"/><text class="ti" text-anchor="middle" x="317" y="45">10</text><rect class="cl" height="34" rx="3" width="70" x="376" y="24"/><text class="ti" text-anchor="middle" x="411" y="45">00</text><rect class="cl" height="34" rx="3" width="70" x="450" y="24"/><text class="ti" text-anchor="middle" x="485" y="45">00</text><rect class="cl" height="34" rx="3" width="70" x="524" y="24"/><text class="ti" text-anchor="middle" x="559" y="45">77</text><rect class="cl" height="34" rx="3" width="70" x="598" y="24"/><text class="ti" text-anchor="middle" x="633" y="45">03</text><text class="ts" x="60" y="78">word 0: index and opcode</text><text class="ts" x="376" y="78">word 1: QPN and ds</text></svg>',
      options: [
        'RDMA read, WQE index 300, QPN 0x77',
        'Fetch-add, WQE index 12, QPN 0x77',
        'RDMA read, WQE index 44, QPN 0x7704',
        'RDMA write, WQE index 300, QPN 0x77',
      ],
      read: 'Read: <a href="#bytes">Queues, doorbells, and completions in bytes</a>',
      why: '<p>The first word is index &lt;&lt; 8 | opcode. 0x00012c10 gives opcode 0x10 (read) and index 0x12c = 300. The second word is QPN &lt;&lt; 8 | ds. 0x00007703 gives QPN 0x77 and ds 3.</p>',
    },
    {
      id: 'r16',
      kind: 'mc',
      answer: '0',
      q: 'The CQ has 8 entries. The consumer index is 21, so the reader looks at entry 5. The number in each cell is the owner bit. Is entry 5 new?',
      fig: '<svg aria-label="Figure for puzzle 16" role="img" viewBox="0 0 960 120"><rect class="cl" height="36" rx="3" width="96" x="60" y="24"/><text class="ti" text-anchor="middle" x="108" y="46">0 : own 0</text><rect class="cl" height="36" rx="3" width="96" x="160" y="24"/><text class="ti" text-anchor="middle" x="208" y="46">1 : own 0</text><rect class="cl" height="36" rx="3" width="96" x="260" y="24"/><text class="ti" text-anchor="middle" x="308" y="46">2 : own 0</text><rect class="cl" height="36" rx="3" width="96" x="360" y="24"/><text class="ti" text-anchor="middle" x="408" y="46">3 : own 0</text><rect class="cl" height="36" rx="3" width="96" x="460" y="24"/><text class="ti" text-anchor="middle" x="508" y="46">4 : own 0</text><rect class="bx2" height="36" rx="3" width="96" x="560" y="24"/><text class="ti" text-anchor="middle" x="608" y="46">5 : own 1</text><rect class="bx2" height="36" rx="3" width="96" x="660" y="24"/><text class="ti" text-anchor="middle" x="708" y="46">6 : own 1</text><rect class="bx2" height="36" rx="3" width="96" x="760" y="24"/><text class="ti" text-anchor="middle" x="808" y="46">7 : own 1</text><line class="e a" marker-end="url(#ara)" x1="608" x2="608" y1="100" y2="64"/><text class="ts ta" x="624" y="96">consumer index = 21</text></svg>',
      options: [
        'No. The expected owner bit is 0',
        'Yes. An owner bit of 1 always means new',
        'Yes. The expected owner bit is 1',
        'No. Entry 5 is in the error state, so skip it',
      ],
      read: 'Read: <a href="#bytes">Queues, doorbells, and completions in bytes</a>',
      why: '<p>21 / 8 = 2, so the reader is in lap 2. The expected owner bit is 2 &amp; 1 = 0. Entry 5 has 1, so it is from lap 1. The reader must wait.</p>',
    },
    {
      id: 'r17',
      kind: 'mc',
      answer: '0',
      q: 'The boxes show three writes of a send post. What is the correct order?',
      fig: '<svg aria-label="Figure for puzzle 17" role="img" viewBox="0 0 960 100"><rect class="dst" height="56" rx="6" width="260" x="40" y="20"/><text class="tb td" x="50" y="38">A · doorbell register</text><text class="ti" x="50" y="54">8 bytes, MMIO to the UAR</text><rect class="bx2" height="56" rx="6" width="260" x="350" y="20"/><text class="tb" x="360" y="38">B · WQE</text><text class="ti" x="360" y="54">64 bytes, SQ ring</text><rect class="cl" height="56" rx="6" width="260" x="660" y="20"/><text class="tb tc" x="670" y="38">C · doorbell record</text><text class="ti" x="670" y="54">4 bytes, memory</text></svg>',
      options: ['B, C, A', 'A, B, C', 'C, B, A', 'B, A, C'],
      read: 'Read: <a href="#bytes">Queues, doorbells, and completions in bytes</a>',
      why: '<p>First the WQE, then the doorbell record, then the doorbell register. A barrier is necessary after the WQE and after the record. The NIC can read the WQE immediately after A.</p>',
    },
    {
      id: 'r18',
      kind: 'mc',
      answer: '1',
      q: 'A program posts RDMA writes without <code>IBV_SEND_SIGNALED</code>. The SQ has 256 slots. The program works for 256 writes. Then <code>ibv_post_send</code> returns <code>ENOMEM</code> for all later calls. Why?',
      options: [
        'The rkey is valid for 256 writes only',
        'No CQE comes, so the software never knows that slots are free',
        'The receiver used all its receive WQEs and must post more of them',
        'The NIC stops a QP after 256 unsignaled writes',
      ],
      read: 'Read: <a href="#bytes">Queues, doorbells, and completions in bytes</a>',
      why: '<p>The driver releases slots only when it polls a CQE for that slot or a later one. The writes are complete, but the driver does not know. Signal one request for each half ring.</p>',
    },
    {
      id: 'r19',
      kind: 'num',
      answer: '92',
      q: 'An SQ has 128 slots. The program posted 100 writes, with index 0 to 99. Each 32nd write is signaled. It polled two CQEs: for index 31 and for index 63. How many slots are free?',
      fig: '<svg aria-label="Figure for puzzle 19" role="img" viewBox="0 0 960 110"><rect class="bx2" height="36" rx="3" width="200" x="40" y="24"/><text class="ti" text-anchor="middle" x="140" y="46">0 to 31, complete</text><rect class="bx2" height="36" rx="3" width="200" x="244" y="24"/><text class="ti" text-anchor="middle" x="344" y="46">32 to 63, complete</text><rect class="acc" height="36" rx="3" width="230" x="448" y="24"/><text class="ti" text-anchor="middle" x="563" y="46">64 to 99, in flight</text><rect class="bx" height="36" rx="3" width="230" x="682" y="24"/><text class="ti" text-anchor="middle" x="797" y="46">free</text><text class="ts" x="180" y="84">CQE 31</text><text class="ts" x="390" y="84">CQE 63</text></svg>',
      tol: 0.0,
      unit: 'slots',
      read: 'Read: <a href="#bytes">Queues, doorbells, and completions in bytes</a>',
      why: '<p>The CQE for index 63 proves that the writes 0 to 63 are complete. 100 − 64 = 36 slots are in use. 128 − 36 = 92 slots are free.</p>',
    },
    {
      id: 'r20',
      kind: 'mc',
      answer: '2',
      q: 'Why does the driver write a doorbell record in memory and also a doorbell register?',
      options: [
        'The record tells the remote NIC how many WQEs will come',
        'The register is too slow if more than one QP uses the same page',
        'The NIC can drop a doorbell write, and the record lets it recover',
        'The record contains the lkey of the SQ ring',
      ],
      read: 'Read: <a href="#bytes">Queues, doorbells, and completions in bytes</a>',
      why: '<p>The register is the fast signal. The record is the safe copy of the producer index. The reliable doorbell function of ConnectX-8 removes this requirement.</p>',
    },
    {
      id: 'r21',
      kind: 'mc',
      answer: '0',
      q: 'For one RDMA write, which NIC checks which key?',
      options: [
        'The local NIC checks the lkey, and the remote NIC checks the rkey',
        'The CPU driver checks the lkey, and the remote NIC checks the rkey',
        'The local NIC checks both keys',
        'The remote NIC checks both keys',
      ],
      read: 'Read: <a href="#objects">Verbs objects, and what each one is in hardware</a>',
      why: '<p>The local NIC reads the source buffer, so it checks the lkey. The rkey travels in the RETH of the first packet, and the remote NIC checks it before it writes.</p>',
    },
    {
      id: 'r22',
      kind: 'num',
      answer: '3',
      q: 'The path MTU is 4,096 bytes. How many packets does a write of 10,000 bytes need?',
      tol: 0.0,
      unit: 'packets',
      read: 'Read: <a href="#wire">Packets on the wire, and how RC recovers</a>',
      why: '<p>4,096 + 4,096 + 1,808 = 10,000. The first packet has the RETH. The last packet has the opcode <code>WRITE LAST</code>.</p>',
    },
    {
      id: 'r23',
      kind: 'num',
      answer: '508',
      q: 'A QP sends three writes of 9,000 bytes each. The path MTU is 4,096. The PSN of the first packet is 500. What is the PSN of the last packet?',
      tol: 0.0,
      unit: '',
      read: 'Read: <a href="#wire">Packets on the wire, and how RC recovers</a>',
      why: '<p>Each write needs 3 packets. The three writes use 9 PSNs: 500 to 508.</p>',
    },
    {
      id: 'r24',
      kind: 'mc',
      answer: '3',
      q: 'The sender sends PSN 10, 11, 12, and 13. Packet 11 is lost. The receiver uses the classic RC design. Which packets does the sender send again after the NAK?',
      fig: '<svg aria-label="Figure for puzzle 24" role="img" viewBox="0 0 960 170"><text class="ts" x="20" y="20">sender</text><text class="ts" x="20" y="160">receiver</text><line class="e" x1="90" x2="940" y1="16" y2="16"/><line class="e" x1="90" x2="940" y1="156" y2="156"/><line class="e a" marker-end="url(#ara)" x1="140" x2="200" y1="16" y2="154"/><text class="ts" x="180" y="60">10</text><line class="e w" x1="260" x2="290" y1="16" y2="90"/><text class="ts tw" x="284" y="106">x 11</text><line class="e a" marker-end="url(#ara)" x1="380" x2="440" y1="16" y2="154"/><text class="ts" x="420" y="60">12</text><line class="e a" marker-end="url(#ara)" x1="500" x2="560" y1="16" y2="154"/><text class="ts" x="540" y="60">13</text><line class="e d" marker-end="url(#ard)" x1="620" x2="680" y1="156" y2="18"/><text class="ts" x="664" y="100">NAK 11</text><line class="e a" marker-end="url(#ara)" x1="740" x2="800" y1="16" y2="154"/><text class="ts" x="780" y="60">?</text></svg>',
      options: ['Only 11', '10, 11, 12, and 13', '12 and 13', '11, 12, and 13'],
      read: 'Read: <a href="#wire">Packets on the wire, and how RC recovers</a>',
      why: '<p>The classic receiver drops 12 and 13 because 11 is missing. The sender goes back to PSN 11. With selective retransmission, only 11 is necessary.</p>',
    },
    {
      id: 'r25',
      kind: 'mc',
      answer: '3',
      q: 'The CQ contains these statuses, from old to new. What is the cause of the failure?',
      fig: '<svg aria-label="Figure for puzzle 25" role="img" viewBox="0 0 960 80"><rect class="cl" height="36" rx="3" width="130" x="40" y="20"/><text class="ti" text-anchor="middle" x="105" y="42">0 success</text><rect class="cl" height="36" rx="3" width="130" x="180" y="20"/><text class="ti" text-anchor="middle" x="245" y="42">0 success</text><rect class="hst" height="36" rx="3" width="130" x="320" y="20"/><text class="ti" text-anchor="middle" x="385" y="42">10</text><rect class="bx2" height="36" rx="3" width="130" x="460" y="20"/><text class="ti" text-anchor="middle" x="525" y="42">5</text><rect class="bx2" height="36" rx="3" width="130" x="600" y="20"/><text class="ti" text-anchor="middle" x="665" y="42">5</text><rect class="bx2" height="36" rx="3" width="130" x="740" y="20"/><text class="ti" text-anchor="middle" x="805" y="42">5</text></svg>',
      options: [
        'The software flushed the QP two times after the two good writes',
        'The link between the nodes is down',
        'The peer did not post receive WQEs',
        'A bad rkey, a bad address, or a missing access flag at the peer',
      ],
      read: 'Read: <a href="#wire">Packets on the wire, and how RC recovers</a>',
      why: '<p>Look at the first error: status 10 is <code>IBV_WC_REM_ACCESS_ERR</code>. Status 5 (WR_FLUSH_ERR) only shows that the QP was already in the ERR state. A failed link gives status 12.</p>',
    },
    {
      id: 'r26',
      kind: 'num',
      answer: '384.6',
      q: 'The path MTU is 2,048 bytes. Each RoCEv2 packet adds 82 bytes on the wire, with the preamble and the gap. What is the maximum payload rate on a 400 Gb/s link?',
      tol: 2.0,
      unit: 'Gb/s',
      read: 'Read: <a href="#wire">Packets on the wire, and how RC recovers</a>',
      why: '<p>2048 / (2048 + 82) = 0.9615. Multiply by 400: 384.6 Gb/s.</p>',
    },
    {
      id: 'r27',
      kind: 'num',
      answer: '4',
      q: 'A QP permits 16 atomics in flight. The round trip is 4 µs. What is the maximum rate of fetch-adds on this QP?',
      tol: 0.05,
      unit: 'M/s',
      read: 'Read: <a href="#wire">Packets on the wire, and how RC recovers</a>',
      why: '<p>16 / 4 µs = 4 per µs = 4 M/s. To get more signals, use more QPs, or use one signal for many writes.</p>',
    },
    {
      id: 'r28',
      kind: 'mc',
      answer: '3',
      q: 'A sender writes the payload on QP 1 and the fetch-add on QP 2. The two QPs go to the same GPU. The receiver sometimes reads old data. Why?',
      fig: '<svg aria-label="Figure for puzzle 28" role="img" viewBox="0 0 960 150"><rect class="acc" height="90" rx="6" width="130" x="30" y="30"/><text class="tb ta" x="40" y="48">Sender</text><rect class="acc" height="90" rx="6" width="130" x="800" y="30"/><text class="tb ta" x="810" y="48">Receiver</text><line class="e a" marker-end="url(#ara)" x1="160" x2="798" y1="56" y2="56"/><text class="ts" x="400" y="48">QP 1: write, 64 KB</text><line class="e d" marker-end="url(#ard)" x1="160" x2="798" y1="98" y2="98"/><text class="ts" x="390" y="118">QP 2: fetch-add, 8 bytes</text></svg>',
      options: [
        'The receiver needs a larger CQ',
        'Fetch-add always passes an older write',
        'The payload must be smaller than one MTU',
        'RC gives order only in one QP',
      ],
      read: 'Read: <a href="#order">Order, completion, and visibility on GPU memory</a>',
      why: '<p>The two QPs can use different paths and different engines in the NIC. Put the write and its signal on the same QP, or wait for the CQE of the write before you post the signal.</p>',
    },
    {
      id: 'r29',
      kind: 'mc',
      answer: '3',
      q: 'The sender gets a successful CQE for an RC write into remote GPU memory. What does it prove?',
      options: [
        'The remote CPU received a CQE',
        'The remote kernel has read the data',
        'The data is visible to each kernel that runs on the peer GPU',
        'The remote NIC accepted the data, and the source buffer is free',
      ],
      read: 'Read: <a href="#order">Order, completion, and visibility on GPU memory</a>',
      why: '<p>A CQE at the sender is local completion. The ACK comes from the remote NIC. It does not prove visibility for the remote kernel, and a plain write makes no remote CQE.</p>',
    },
    {
      id: 'r30',
      kind: 'mc',
      answer: '2',
      q: 'On an A100 server, this sequence sometimes gives old data in step 4. What is the correct repair?',
      fig: '<svg aria-label="Figure for puzzle 30" role="img" viewBox="0 0 960 90"><rect class="dst" height="50" rx="6" width="215" x="20" y="20"/><text class="tb td" x="30" y="38">1 · NIC DMA</text><text class="ti" x="30" y="54">payload to GPU</text><rect class="hst" height="50" rx="6" width="215" x="255" y="20"/><text class="tb th" x="265" y="38">2 · CPU polls CQE</text><text class="ti" x="265" y="54">in host memory</text><rect class="hst" height="50" rx="6" width="215" x="490" y="20"/><text class="tb th" x="500" y="38">3 · CPU launches</text><text class="ti" x="500" y="54">a kernel</text><rect class="acc" height="50" rx="6" width="215" x="725" y="20"/><text class="tb ta" x="735" y="38">4 · kernel reads</text><text class="ti" x="735" y="54">the payload</text><line class="e" marker-end="url(#ar)" x1="235" x2="253" y1="45" y2="45"/><line class="e" marker-end="url(#ar)" x1="470" x2="488" y1="45" y2="45"/><line class="e" marker-end="url(#ar)" x1="705" x2="723" y1="45" y2="45"/></svg>',
      options: [
        'Between steps 1 and 2, post more receive WQEs so that the CQE comes later',
        'Before step 1, increase the QP timeout',
        'Between steps 2 and 3, post an RDMA read of the same memory and wait for it',
        'In step 4, use a larger block size',
      ],
      read: 'Read: <a href="#order">Order, completion, and visibility on GPU memory</a>',
      why: '<p>The CQE goes to host memory, and the payload goes to the GPU. The CQE can win. A loopback read on the same path pushes the payload into GPU memory. NCCL does this on Ampere and earlier.</p>',
    },
    {
      id: 'r31',
      kind: 'mc',
      answer: '1',
      q: 'A kernel writes the payload, calls <code>__threadfence()</code>, writes the WQE, and rings the doorbell. Sometimes the NIC sends old payload bytes. What must change?',
      options: [
        'Use <code>__threadfence_block()</code> in place of <code>__threadfence()</code>, for speed and order',
        'Use <code>__threadfence_system()</code> between the payload and the doorbell',
        'Use a larger SQ',
        'Use <code>__syncthreads()</code> after the doorbell',
      ],
      read: 'Read: <a href="#order">Order, completion, and visibility on GPU memory</a>',
      why: '<p>The scope of <code>__threadfence()</code> is the device. The NIC is a different observer on PCIe, so the release must have system scope.</p>',
    },
    {
      id: 'r32',
      kind: 'mc',
      answer: '2',
      q: 'Two separate writes go to the same QP: data, then a flag. The receiver polls the flag. Then a person registers the memory with <code>IBV_ACCESS_RELAXED_ORDERING</code> to get more bandwidth. What happens?',
      options: [
        'The flag write gets an error CQE',
        'The data can arrive at an incorrect address',
        'The flag can be visible before the data',
        'Nothing changes, because RC keeps the order',
      ],
      read: 'Read: <a href="#order">Order, completion, and visibility on GPU memory</a>',
      why: '<p>RC still processes the messages in order, but the PCIe writes at the receiver can now pass each other. The pattern "poll on a flag" is not safe. Use a completion event, such as a write with immediate.</p>',
    },
    {
      id: 'r33',
      kind: 'mc',
      answer: '2',
      q: 'A sender uses RDMA write with immediate. The receiver has no receive WQE. What happens?',
      options: [
        'The write becomes a plain write',
        'The receiver NIC makes a receive WQE',
        'The receiver NIC sends an RNR NAK, and the sender tries again later',
        'The data is written, but the NIC drops the immediate value without an error',
      ],
      read: 'Read: <a href="#objects">Verbs objects, and what each one is in hardware</a>',
      why: '<p>The operation uses one receive WQE for its CQE. If the RNR retry count is 7, the sender tries again without a limit. Then the problem looks like a program that stopped.</p>',
    },
    {
      id: 'r35',
      kind: 'num',
      answer: '200',
      q: 'A small write takes 4 µs. The link gives 50 GB/s. With one message in flight, which message size gives half of the bandwidth?',
      tol: 4.0,
      unit: 'KB',
      read: 'Read: <a href="#perf">A performance model that you can calculate</a>',
      why: '<p>N½ = t0 × B = 4 µs × 50 GB/s = 200,000 bytes = 200 KB.</p>',
    },
    {
      id: 'r36',
      kind: 'num',
      answer: '38',
      q: 'The round trip is 6 µs on a 400 Gb/s link. Messages have 8,000 bytes. What is the minimum number of messages in flight to fill the link?',
      tol: 0.5,
      unit: 'messages',
      read: 'Read: <a href="#perf">A performance model that you can calculate</a>',
      why: '<p>BDP = 6 µs × 50 GB/s = 300,000 bytes. 300,000 / 8,000 = 37.5, so 38 messages are necessary.</p>',
    },
    {
      id: 'r37',
      kind: 'num',
      answer: '13.95',
      q: 'A model sends tokens of 3,584 bytes. How many messages each second fill a 400 Gb/s link? Ignore headers.',
      tol: 0.15,
      unit: 'M/s',
      read: 'Read: <a href="#perf">A performance model that you can calculate</a>',
      why: '<p>50 × 10⁹ / 3,584 = 13.95 × 10⁶. Smaller tokens make the control path more difficult. The work of the link stays the same.</p>',
    },
    {
      id: 'r38',
      kind: 'num',
      answer: '7.85',
      q: 'Tokens have 7,168 bytes. After each 8 tokens, the GPU sends one fetch-add. How many WQEs each second are necessary to fill 400 Gb/s with tokens?',
      tol: 0.08,
      unit: 'M/s',
      read: 'Read: <a href="#perf">A performance model that you can calculate</a>',
      why: '<p>Tokens: 50 × 10⁹ / 7,168 = 6.98 M/s. Signals: 6.98 / 8 = 0.87 M/s. The sum is 7.85 M/s. With one signal for each token, it is 13.95 M/s.</p>',
    },
    {
      id: 'r50',
      kind: 'num',
      answer: '1.1',
      q: 'The figure shows the time of each step of a one-way 64-byte write. With BlueFlame and inline data, the NIC does not read the WQE or the payload by DMA. What is the new one-way time?',
      fig: '<svg aria-label="Figure for puzzle 50" role="img" viewBox="0 0 960 90"><rect class="cl" height="40" rx="3" width="120" x="40" y="24"/><text class="ti" text-anchor="middle" x="100" y="48">doorbell 0.3</text><rect class="dst" height="40" rx="3" width="220" x="164" y="24"/><text class="ti" text-anchor="middle" x="274" y="48">read WQE 0.7</text><rect class="acc" height="40" rx="3" width="220" x="388" y="24"/><text class="ti" text-anchor="middle" x="498" y="48">read payload 0.7</text><rect class="bx2" height="40" rx="3" width="170" x="612" y="24"/><text class="ti" text-anchor="middle" x="697" y="48">wire 0.5</text><rect class="dst" height="40" rx="3" width="130" x="786" y="24"/><text class="ti" text-anchor="middle" x="851" y="48">write 0.3</text></svg>',
      tol: 0.02,
      unit: 'µs',
      read: 'Read: <a href="#life">The life of one RDMA write</a>',
      why: '<p>Remove the two DMA reads: 0.3 + 0.5 + 0.3 = 1.1 µs. The old time is 2.5 µs. The numbers in the figure are examples, but they have the correct order of size.</p>',
    },
  ];
  (function () {
    const KEY = 'nccl-internals-5-rdma-from-first-principles:puzzles';
    const root = $('puzzles-viz');
    if (!root) return;
    let saved = {};
    try {
      saved = JSON.parse(localStorage.getItem(KEY) || '{}') || {};
    } catch (e) {
      saved = {};
    }
    const keep = () => {
      try {
        localStorage.setItem(KEY, JSON.stringify(saved));
      } catch (e) {
        /* private mode */
      }
    };
    const answerBody = (p) =>
      p.kind === 'mc'
        ? '<div class="opts" role="group" aria-label="Answers">' +
          p.options
            .map(
              (o, i) =>
                '<button type="button" class="opt" data-i="' +
                i +
                '"><b>' +
                'ABCDEF'[i] +
                '</b><span>' +
                o +
                '</span></button>',
            )
            .join('') +
          '</div>'
        : '<form class="numf"><input type="text" inputmode="decimal" autocomplete="off" aria-label="Your answer"><span class="mono">' +
          p.unit +
          '</span><button type="submit" class="chip">Check</button><button type="button" class="chip show">Show answer</button></form>';
    root.innerHTML =
      '<div class="qbar"><div><b class="score"></b> <span class="done"></span></div><progress max="' +
      PUZZLES.length +
      '" value="0" aria-label="Progress"></progress><button type="button" class="chip next">Next open puzzle</button><button type="button" class="chip reset">Reset</button></div>' +
      PUZZLES.map(
        (p, n) =>
          '<article class="q" id="puzzle-' +
          (n + 1) +
          '"><div class="qh"><span class="qn">' +
          (n + 1) +
          '</span><p>' +
          p.q +
          '</p></div>' +
          (p.fig ? '<div class="scroll fig-in">' + p.fig + '</div>' : '') +
          answerBody(p) +
          '<div class="ans" hidden><b class="verdict"></b>' +
          p.why +
          (p.read ? '<p class="ts-note">' + p.read + '</p>' : '') +
          '</div></article>',
      ).join('');
    const cards = [...root.querySelectorAll('.q')];
    function show(i) {
      const p = PUZZLES[i],
        q = cards[i],
        s = saved[p.id];
      q.classList.toggle('ok', !!s && s.ok);
      q.classList.toggle('no', !!s && !s.ok);
      q.querySelector('.ans').hidden = !s;
      q.querySelectorAll('.opt').forEach((o) => {
        o.disabled = !!s;
        o.classList.toggle('right', !!s && o.dataset.i === p.answer);
        o.classList.toggle('wrong', !!s && !s.ok && o.dataset.i === s.v);
      });
      q.querySelectorAll('form input, form button').forEach((x) => {
        x.disabled = !!s;
      });
      if (s)
        q.querySelector('.verdict').textContent =
          (s.ok ? '✓ Correct.' : '✗ Not correct.') +
          (p.kind === 'num'
            ? ' The answer is ' + Number(p.answer).toLocaleString('en-US') + ' ' + p.unit + '.'
            : '');
    }
    function bar() {
      const done = PUZZLES.filter((p) => saved[p.id]);
      root.querySelector('.score').textContent =
        done.filter((p) => saved[p.id].ok).length + ' / ' + PUZZLES.length;
      root.querySelector('.done').textContent = 'correct, ' + (PUZZLES.length - done.length) + ' open';
      root.querySelector('progress').value = done.length;
    }
    function answer(i, v, ok) {
      saved[PUZZLES[i].id] = { v, ok };
      keep();
      show(i);
      bar();
    }
    PUZZLES.forEach((p, i) => {
      const q = cards[i];
      q.querySelectorAll('.opt').forEach((o) => {
        o.onclick = () => answer(i, o.dataset.i, o.dataset.i === p.answer);
      });
      const f = q.querySelector('form');
      if (f) {
        const input = f.querySelector('input');
        input.oninput = () => input.setCustomValidity('');
        f.onsubmit = (e) => {
          e.preventDefault();
          const x = parseFloat(input.value.replace(/[,\s]/g, ''));
          if (!isFinite(x)) {
            input.setCustomValidity('Write a number.');
            input.reportValidity();
            return;
          }
          answer(i, input.value, Math.abs(x - Number(p.answer)) <= p.tol + 1e-9);
        };
        f.querySelector('.show').onclick = () => answer(i, '', false);
        if (saved[p.id]) input.value = saved[p.id].v;
      }
      show(i);
    });
    root.querySelector('.next').onclick = () => {
      const i = PUZZLES.findIndex((p) => !saved[p.id]);
      if (i >= 0) cards[i].scrollIntoView({ behavior: 'smooth', block: 'center' });
    };
    root.querySelector('.reset').onclick = () => {
      if (!confirm('Delete all answers?')) return;
      saved = {};
      keep();
      root.querySelectorAll('input').forEach((x) => {
        x.value = '';
      });
      PUZZLES.forEach((p, i) => show(i));
      bar();
    };
    bar();
  })();
})();
