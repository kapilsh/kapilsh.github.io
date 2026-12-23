/* NCCL Internals - 2: Rings, Trees, and Pairs
 * Figures, calculators and puzzles for _posts/2026-12-23-nccl-internals-2-rings-trees-and-pairs.md.
 * Each block below fills one container of the post. */
(function () {
  'use strict';
  /* Output of the NCCL 2.32.7 tuning code: predicted time in µs for 25 sizes, from 1 KiB to 16 GiB. */
  const MODEL = [
    {
      id: 'h2',
      n: 'HGX H100, 2 nodes',
      d: {
        ar: {
          c: {
            'NVLSTree/Simple': [
              66.8, 66.81, 66.82, 66.83, 66.87, 66.93, 67.07, 67.33, 67.86, 68.93, 71.06, 75.32, 83.84, 100.9,
              134.9, 203.1, 339.4, 612.0, 1157.0, 2248.0, 4428.0, 8790.0, 17510.0, 34960.0, 69850.0,
            ],
            'Ring/Simple': [
              131.6, 131.6, 131.6, 131.6, 184.3, 184.4, 184.6, 184.9, 185.5, 186.8, 189.4, 194.5, 204.7,
              225.2, 266.2, 348.1, 511.9, 839.6, 1495.0, 2806.0, 5427.0, 10670.0, 21160.0, 42130.0, 84070.0,
            ],
            'Ring/LL128': [
              75.21, 75.21, 75.23, 75.25, 75.3, 75.41, 75.62, 76.04, 76.87, 78.55, 81.9, 88.59, 102.0, 128.8,
              182.3, 289.5, 503.8, 932.3, 1789.0, 3504.0, 6932.0, 13790.0, 27500.0, 54930.0, 109800.0,
            ],
            'Ring/LL': [
              40.05, 40.1, 40.2, 40.39, 40.79, 41.58, 43.15, 46.3, 52.6, 65.21, 90.41, 140.8, 241.6, 443.3,
              846.6, 1653.0, 3266.0, 6493.0, 12950.0, 25850.0, 51660.0, 103300.0, 206500.0, 413000.0,
              826000.0,
            ],
            'Tree/Simple': [
              92.41, 92.42, 92.43, 92.47, 92.57, 92.79, 93.18, 94.26, 96.12, 99.85, 107.3, 117.2, 135.0,
              166.9, 262.7, 432.9, 688.4, 1152.0, 2211.0, 3906.0, 7721.0, 15350.0, 30610.0, 61120.0, 122100.0,
            ],
            'Tree/LL128': [
              48.51, 48.52, 48.54, 48.58, 48.66, 48.88, 49.38, 50.25, 52.0, 55.5, 62.51, 76.51, 90.52, 123.2,
              197.9, 347.3, 646.1, 1124.0, 2200.0, 4351.0, 8654.0, 17260.0, 34470.0, 68890.0, 137700.0,
            ],
            'Tree/LL': [
              25.27, 25.35, 25.55, 25.91, 26.61, 28.02, 31.79, 41.02, 64.74, 104.3, 151.7, 236.1, 386.7,
              657.8, 1150.0, 2050.0, 4074.0, 8123.0, 16220.0, 32420.0, 64810.0, 129600.0, 259100.0, 518300.0,
              1037000.0,
            ],
          },
          w: [
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL128',
            'Tree/LL128',
            'Tree/LL128',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
          ],
          ch: [1, 1, 1, 2, 4, 8, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
          wp: [
            20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
            20,
          ],
        },
      },
      r: 16,
    },
    {
      id: 'h16',
      n: 'HGX H100, 16 nodes',
      d: {
        ar: {
          c: {
            'NVLSTree/Simple': [
              192.2, 192.2, 192.2, 192.2, 192.3, 192.4, 192.6, 192.9, 193.6, 195.1, 197.9, 203.6, 215.1,
              237.9, 283.7, 375.1, 558.0, 923.9, 1656.0, 3119.0, 6046.0, 11900.0, 23610.0, 47020.0, 93850.0,
            ],
            'Ring/Simple': [
              1190.0, 1190.0, 1190.0, 1190.0, 1190.0, 1190.0, 1190.0, 1667.0, 1667.0, 1669.0, 1671.0, 1677.0,
              1688.0, 1709.0, 1753.0, 1839.0, 2013.0, 2360.0, 3053.0, 4440.0, 7215.0, 12760.0, 23860.0,
              46060.0, 90450.0,
            ],
            'Ring/LL128': [
              559.6, 559.6, 559.6, 559.7, 559.7, 559.8, 560.0, 560.5, 561.4, 563.1, 566.7, 573.8, 587.9,
              616.3, 673.0, 786.4, 1013.0, 1467.0, 2374.0, 4188.0, 7817.0, 15070.0, 29590.0, 58620.0,
              116700.0,
            ],
            'Ring/LL': [
              311.7, 311.8, 312.0, 312.4, 313.2, 314.8, 318.0, 324.3, 337.1, 362.6, 413.6, 515.6, 719.6,
              1128.0, 1944.0, 3576.0, 6840.0, 13370.0, 26420.0, 52530.0, 104800.0, 209200.0, 418100.0,
              835900.0, 1671000.0,
            ],
            'Tree/Simple': [
              176.4, 176.4, 176.4, 176.5, 176.6, 176.8, 177.3, 178.5, 180.7, 185.0, 193.5, 205.0, 225.4,
              262.1, 372.2, 568.0, 861.7, 1395.0, 2613.0, 4563.0, 8949.0, 17720.0, 35270.0, 70360.0, 140500.0,
            ],
            'Tree/LL128': [
              99.51, 99.52, 99.55, 99.6, 99.71, 99.97, 100.6, 101.7, 103.9, 108.4, 117.2, 134.9, 152.7, 194.0,
              288.6, 477.6, 855.7, 1461.0, 2822.0, 5544.0, 10990.0, 21880.0, 43660.0, 87220.0, 174300.0,
            ],
            'Tree/LL': [
              55.33, 55.5, 55.87, 56.55, 57.9, 60.6, 67.8, 85.44, 130.8, 206.4, 297.1, 458.3, 746.3, 1265.0,
              2205.0, 3925.0, 7796.0, 15540.0, 31020.0, 61980.0, 123900.0, 247700.0, 495400.0, 990800.0,
              1982000.0,
            ],
          },
          w: [
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL',
            'Tree/LL128',
            'Tree/LL128',
            'Tree/LL128',
            'Tree/LL128',
            'Tree/LL128',
            'Tree/LL128',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
          ch: [1, 1, 1, 2, 4, 8, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
          wp: [
            20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 17,
            17,
          ],
        },
      },
      r: 128,
    },
  ];

  var $ = function (i) {
    return document.getElementById(i);
  };

  /* Schedules. Each one is a list of steps on a small model of the buffers. A mask holds the set of ranks that contributed. */
  var SC = (function () {
    function Sim(o) {
      o.st = [];
      for (var r = 0; r < o.R; r++) {
        o.st[r] = [];
        for (var b = 0; b < o.B; b++) o.st[r][b] = o.init(r, b);
      }
      o.states = [copy(o.st)];
      o.steps = [];
      o.step = function (c, f) {
        var pre = copy(o.st),
          m = [],
          w = [];
        var put = function (r, b, k, op) {
          w.push([r, b, k, op]);
        };
        var A = {
          send: function (a, z, b, op, via, keep) {
            var k = pre[a][b];
            if (!k) throw Error(o.id + ': empty send ' + a + '>' + z + ' b' + b);
            m.push({ a: [a, b], z: [z, b], k: k, via: via, t0: 0, t1: 1 });
            put(z, b, k, op);
            if (op === 'add' && !keep) put(a, b, 0, 'clr');
          },
          xfer: function (a, ba, z, bz, via) {
            var k = pre[a][ba];
            if (!k) throw Error(o.id + ': empty xfer');
            m.push({ a: [a, ba], z: [z, bz], k: k, via: via, t0: 0, t1: 1 });
            put(z, bz, k, 'set');
          },
          local: function (r, b1, b2) {
            var k = pre[r][b1];
            m.push({ a: [r, b1], z: [r, b2], k: k, t0: 0, t1: 1 });
            put(r, b2, k, 'add');
          },
          gather: function (src, b, p, z, keep) {
            var k = 0;
            src.forEach(function (s) {
              if (k & pre[s][b]) throw Error('overlap');
              k |= pre[s][b];
              m.push({ a: [s, b], p: p, k: pre[s][b], t0: 0, t1: 0.5 });
              if (s !== z && !keep) put(s, b, 0, 'clr');
            });
            (Array.isArray(z) ? z : [z]).forEach(function (q) {
              m.push({ p0: p, z: [q, b], k: k, t0: 0.5, t1: 1 });
              put(q, b, k, 'set');
            });
          },
          cast: function (s, b, p, zs) {
            var k = pre[s][b];
            if (!k) throw Error(o.id + ': empty cast');
            m.push({ a: [s, b], p: p, k: k, t0: 0, t1: 0.5 });
            zs.forEach(function (z) {
              m.push({ p0: p, z: [z, b], k: k, t0: 0.5, t1: 1 });
              put(z, b, k, 'set');
            });
          },
        };
        f(A, pre);
        w.filter(function (x) {
          return x[3] === 'clr';
        }).forEach(function (x) {
          o.st[x[0]][x[1]] = 0;
        });
        w.forEach(function (x) {
          if (x[3] === 'set') o.st[x[0]][x[1]] = x[2];
          if (x[3] === 'add') {
            if (o.st[x[0]][x[1]] & x[2]) throw Error(o.id + ': counted twice r' + x[0] + ' b' + x[1]);
            o.st[x[0]][x[1]] |= x[2];
          }
        });
        o.steps.push({ c: c, m: m });
        o.states.push(copy(o.st));
      };
      return o;
    }
    function copy(s) {
      return s.map(function (r) {
        return r.slice();
      });
    }
    function each(n, f) {
      for (var i = 0; i < n; i++) f(i);
    }
    var ring = [
      [10, 26],
      [330, 26],
      [330, 196],
      [10, 196],
    ];
    var rl = [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
      ],
      ml = rl.concat([
        [0, 2],
        [1, 3],
      ]);

    var all = function (R) {
        return function () {
          return (1 << R) - 1;
        };
      },
      own = function (r) {
        return 1 << r;
      };
    var S = {};
    function ringRS(o, A, k, N) {
      each(N, function (r) {
        A.send(r, (r + 1) % N, (r - 1 - k + 2 * N) % N, 'add');
      });
    }
    function ringAG(o, A, k, N, op) {
      each(N, function (r) {
        A.send(r, (r + 1) % N, (r - k + N) % N, op || 'set');
      });
    }
    S.arRing = function () {
      var o = Sim({
        id: 'arRing',
        R: 4,
        B: 4,
        init: own,
        goal: all(4),
        pos: ring,
        links: rl,
        arrow: 1,
        H: 300,
        mid: ['Ring', '0 → 1 → 2 → 3 → 0'],
      });
      each(3, function (k) {
        o.step(
          [
            'Reduce phase. Each GPU sends one block to the next GPU. The next GPU adds its own data.',
            'Reduce phase. Each block now contains data from two GPUs. It moves one more GPU.',
            'Reduce phase, last step. Each GPU gets one complete block.',
          ][k],
          function (A) {
            ringRS(o, A, k, 4);
          },
        );
      });
      each(3, function (k) {
        o.step(
          [
            'Copy phase. Each GPU sends its complete block. No more math is necessary.',
            'Copy phase. Each GPU passes on the block that it got in the last step.',
            'Copy phase, last step.',
          ][k],
          function (A) {
            ringAG(o, A, k, 4);
          },
        );
      });
      return o;
    };
    S.agRing = function () {
      var o = Sim({
        id: 'agRing',
        ag: 1,
        R: 4,
        B: 4,
        init: function (r, b) {
          return r === b ? 1 << r : 0;
        },
        goal: function (r, b) {
          return 1 << b;
        },
        pos: ring,
        links: rl,
        arrow: 1,
        H: 300,
        mid: ['Ring', '0 → 1 → 2 → 3 → 0'],
      });
      each(3, function (k) {
        o.step(
          [
            'Each GPU sends its own block to the next GPU.',
            'Each GPU passes on the block that it got.',
            'Each GPU passes on one more block. Now all GPUs have all blocks.',
          ][k],
          function (A) {
            ringAG(o, A, k, 4);
          },
        );
      });
      return o;
    };
    S.rsRing = function () {
      var o = Sim({
        id: 'rsRing',
        R: 4,
        B: 4,
        init: own,
        goal: function (r, b) {
          return r === b ? 15 : 0;
        },
        pos: ring,
        links: rl,
        arrow: 1,
        H: 300,
        mid: ['Ring', '0 → 1 → 2 → 3 → 0'],
      });
      each(3, function (k) {
        o.step(
          [
            'Each GPU sends the block that has the longest path. The next GPU adds its data.',
            'The partial sums move one more GPU.',
            'The last step completes one block on each GPU.',
          ][k],
          function (A) {
            ringRS(o, A, k, 4);
          },
        );
      });
      return o;
    };
    S.arTree = function () {
      var o = Sim({
        id: 'arTree',
        R: 4,
        B: 2,
        names: ['Node 0', 'Node 1', 'Node 2', 'Node 3'],
        bw: 104,
        heads: ['A', 'B'],
        init: own,
        goal: all(4),
        pos: [
          [60, 120],
          [272, 120],
          [484, 120],
          [696, 120],
        ],
        arcs: [
          [0, 2, 0],
          [2, 1, 0],
          [2, 3, 0],
          [3, 1, 1],
          [1, 2, 1],
          [1, 0, 1],
        ],
        H: 300,
        notes: [
          [430, 18, 'Tree 1 carries half A. Root: node 0.'],
          [430, 292, 'Tree 2 carries half B. Root: node 3.'],
        ],
      });
      var a = function (A, x, y, b, op) {
        A.send(x, y, b, op, { arc: b });
      };
      o.step('Up. The leaf nodes send both halves to their parents.', function (A) {
        a(A, 1, 2, 0, 'add');
        a(A, 3, 2, 0, 'add');
        a(A, 2, 1, 1, 'add');
        a(A, 0, 1, 1, 'add');
      });
      o.step('Up. The inner nodes add their data and send to the roots.', function (A) {
        a(A, 2, 0, 0, 'add');
        a(A, 1, 3, 1, 'add');
      });
      o.step('Down. Each root has a complete half. It sends the half down.', function (A) {
        a(A, 0, 2, 0, 'set');
        a(A, 3, 1, 1, 'set');
      });
      o.step('Down. The inner nodes send to the leaf nodes.', function (A) {
        a(A, 2, 1, 0, 'set');
        a(A, 2, 3, 0, 'set');
        a(A, 1, 2, 1, 'set');
        a(A, 1, 0, 1, 'set');
      });
      return o;
    };

    function circle() {
      var p = [];
      each(8, function (i) {
        var t = -Math.PI / 2 + (i * Math.PI) / 4;
        p.push([245 + 196 * Math.cos(t) - 43, 206 + 158 * Math.sin(t) - 32]);
      });
      return p;
    }
    S.agPat = function () {
      var o = Sim({
        id: 'agPat',
        ag: 1,
        R: 8,
        B: 8,
        cols: 4,
        cs: 18,
        init: function (r, b) {
          return r === b ? 1 << r : 0;
        },
        goal: function (r, b) {
          return 1 << b;
        },
        pos: circle(),
        H: 416,
        hops: [4, 2, 1],
        dir: -1,
      });
      [4, 2, 1].forEach(function (d) {
        o.step(
          'Hop of ' +
            d +
            '. Each GPU sends ' +
            (4 / d === 1 ? 'its own block' : 4 / d + ' blocks') +
            ' to the GPU that is ' +
            d +
            (d > 1 ? ' places' : ' place') +
            ' before it.',
          function (A, pre) {
            each(8, function (r) {
              var z = (r - d + 8) % 8;
              each(8, function (b) {
                if (pre[r][b]) A.send(r, z, b, 'set');
              });
            });
          },
        );
      });
      return o;
    };
    S.rsPat = function () {
      var o = Sim({
        id: 'rsPat',
        R: 8,
        B: 8,
        cols: 4,
        cs: 18,
        init: own,
        goal: function (r, b) {
          return r === b ? 255 : 0;
        },
        pos: circle(),
        H: 416,
        hops: [1, 2, 4],
        dir: 1,
      });
      [1, 2, 4].forEach(function (d) {
        o.step(
          'Hop of ' +
            d +
            '. Each GPU sends ' +
            4 / d +
            ' partial sum' +
            (d < 4 ? 's' : '') +
            ' to the GPU that is ' +
            d +
            (d > 1 ? ' places' : ' place') +
            ' after it.',
          function (A, pre) {
            each(8, function (r) {
              each(8, function (b) {
                var s = (b - r + 8) % 8;
                if (s && (s & -s) === d && pre[r][b]) A.send(r, (r + d) % 8, b, 'add');
              });
            });
          },
        );
      });
      return o;
    };
    var P3 = [],
      F3 = [],
      H3 = [];
    each(3, function (n) {
      F3.push({ x: 6 + n * 285, y: 20, w: 278, h: 206, t: 'Node ' + n });
      H3.push({ x: 16 + n * 285, y: 52, w: 258, h: 32, t: 'NVSwitch' });
      each(2, function (l) {
        P3.push([16 + n * 285 + l * 132, 142]);
      });
    });

    var ch = function (f) {
      return [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
      ].filter(function (l, i) {
        return i !== f;
      });
    };
    S.brRing = function () {
      var o = Sim({
        id: 'brRing',
        solid: 1,
        R: 4,
        B: 4,
        init: function (r) {
          return r ? 0 : 1;
        },
        goal: function () {
          return 1;
        },
        pos: ring,
        links: ch(3),
        arrow: 1,
        H: 300,
        mid: ['Root: GPU 0', '0 → 1 → 2 → 3'],
      });
      each(6, function (k) {
        o.step(
          [
            'The root sends chunk 0 to the next GPU.',
            'GPU 1 passes on chunk 0. At the same time, the root sends chunk 1.',
            'Three links are busy. Each link carries a different chunk.',
            'The last GPU in the chain keeps the data and sends nothing.',
            'The root has no more chunks. The chain starts to empty.',
            'The last chunk gets to the last GPU.',
          ][k],
          function (A) {
            each(3, function (h) {
              var c = k - h;
              if (c >= 0 && c < 4) A.send(h, h + 1, c, 'set');
            });
          },
        );
      });
      return o;
    };
    S.gvRing = function () {
      var o = Sim({
        id: 'gvRing',
        solid: 1,
        R: 4,
        B: 4,
        heads: ['0a', '0b', '2a', '2b'],
        init: function (r, b) {
          return r === 0 && b < 2 ? 1 : r === 2 && b > 1 ? 4 : 0;
        },
        goal: function (r, b) {
          return b < 2 ? 1 : 4;
        },
        pos: ring,
        links: rl,
        arrow: 1,
        H: 300,
        mid: ['Roots: 0 and 2', 'one ring for both'],
      });
      each(4, function (t) {
        o.step(
          [
            'Both roots send their first chunk.',
            'The first chunks move on. Both roots send their second chunk. All four links are busy.',
            'All four links continue to carry data.',
            'The last chunks arrive.',
          ][t],
          function (A) {
            each(2, function (c) {
              var d = t - c;
              if (d >= 0 && d < 3) {
                A.send(d, (d + 1) % 4, c, 'set');
                A.send((2 + d) % 4, (3 + d) % 4, 2 + c, 'set');
              }
            });
          },
        );
      });
      return o;
    };
    S.rdRing = function () {
      var o = Sim({
        id: 'rdRing',
        R: 4,
        B: 4,
        init: own,
        goal: function (r) {
          return r ? 0 : 15;
        },
        pos: ring,
        links: ch(0),
        arrow: 1,
        H: 300,
        mid: ['Root: GPU 0', '1 → 2 → 3 → 0'],
      });
      each(6, function (k) {
        o.step(
          [
            'GPU 1 is next to the root. It starts the chain with chunk 0.',
            'GPU 2 adds its data to chunk 0 and sends the sum. GPU 1 sends chunk 1.',
            'Three links are busy. The root gets the first complete chunk.',
            'The root gets one complete chunk in each step.',
            'The chain starts to empty.',
            'The last chunk gets to the root.',
          ][k],
          function (A) {
            each(3, function (h) {
              var c = k - h;
              if (c >= 0 && c < 4) A.send(1 + h, (2 + h) % 4, c, 'add');
            });
          },
        );
      });
      return o;
    };
    var sq = [
        [10, 16],
        [330, 16],
        [330, 206],
        [10, 206],
      ],
      ah = ['→0', '→1', '→2', '→3', '←0', '←1', '←2', '←3'];
    function a2a(id, x) {
      return Sim(
        Object.assign(
          {
            id: id,
            solid: 1,
            R: 4,
            B: 8,
            cols: 4,
            rg: 17,
            heads: ah,
            init: function (r, b) {
              return b < 4 ? 1 << r : 0;
            },
            goal: function (r, b) {
              return b < 4 ? 1 << r : 1 << (b - 4);
            },
            pos: sq,
            H: 344,
          },
          x,
        ),
      );
    }
    S.aaP2p = function () {
      var o = a2a('aaP2p', { links: ml, mid: ['', ''] });
      each(4, function (d) {
        o.step(
          [
            'Round 0. Each GPU copies its own block from the send buffer to the receive buffer.',
            'Round 1. Each GPU sends to the next GPU, and receives from the GPU before it.',
            'Round 2. Each GPU sends to the GPU that is 2 places after it.',
            'Round 3. Each GPU sends to the GPU that is 3 places after it.',
          ][d],
          function (A) {
            each(4, function (r) {
              var z = (r + d) % 4;
              A.xfer(r, z, z, 4 + r);
            });
          },
        );
      });
      return o;
    };
    S.aaCe = function () {
      var o = a2a('aaCe', { links: ml });
      o.step('The copy engines of each GPU write all blocks directly to the receive buffers.', function (A) {
        each(4, function (r) {
          each(4, function (z) {
            A.xfer(r, z, z, 4 + r);
          });
        });
      });
      return o;
    };
    S.aaPxn = function () {
      var pp = [],
        h = [];
      each(6, function (i) {
        pp.push([i < 3 ? 30 + i * 122 : 450 + (i - 3) * 122, 122]);
      });
      each(3, function (j) {
        h.push({ x: 22, y: 286 + j * 30, w: 794, h: 26, t: 'Rail ' + j, net: 1, rail: 1 });
      });
      var o = Sim({
        id: 'aaPxn',
        solid: 1,
        R: 6,
        B: 6,
        cols: 3,
        cs: 22,
        rg: 17,
        bw: 112,
        hide: function (r, b) {
          return r > 2 && b < 3;
        },
        heads: ['→3', '→4', '→5', '0', '1', '2'],
        init: function (r, b) {
          return r < 3 && b < 3 ? 1 << r : 0;
        },
        goal: function (r, b) {
          return b < 3 ? (r < 3 ? 1 << r : 0) : 1 << (b - 3);
        },
        pos: pp,
        frames: [
          { x: 22, y: 14, w: 378, h: 246, t: 'Node 0 sends' },
          { x: 442, y: 14, w: 378, h: 246, t: 'Node 1 receives' },
        ],
        hubs: [{ x: 34, y: 46, w: 354, h: 34, t: 'NVSwitch' }].concat(h),
        H: 384,
        vr: 1,
      });
      o.step(
        'Each GPU writes each block to the local GPU that is on the rail of the destination.',
        function (A) {
          each(3, function (i) {
            each(3, function (j) {
              A.xfer(i, j, j, 3 + i, i === j ? undefined : { sw: 1 });
            });
          });
        },
      );
      o.step(
        'Each GPU now has all blocks for one destination. Its NIC sends them on its own rail.',
        function (A) {
          each(3, function (j) {
            each(3, function (i) {
              A.xfer(j, 3 + i, 3 + j, 3 + i, { rail: j });
            });
          });
        },
      );
      return o;
    };
    var star = [];
    each(7, function (i) {
      star.push([0, i + 1]);
    });
    S.scRoot = function () {
      var o = Sim({
        id: 'scRoot',
        ag: 1,
        R: 8,
        B: 8,
        cols: 4,
        cs: 18,
        init: function (r, b) {
          return r ? 0 : 1 << b;
        },
        goal: function (r, b) {
          return !r || r === b ? 1 << b : 0;
        },
        pos: circle(),
        links: star,
        H: 416,
      });
      o.step('The root sends a different block to each GPU. All sends occur at the same time.', function (A) {
        each(7, function (i) {
          A.send(0, i + 1, i + 1, 'set');
        });
      });
      return o;
    };
    S.gaRoot = function () {
      var o = Sim({
        id: 'gaRoot',
        ag: 1,
        R: 8,
        B: 8,
        cols: 4,
        cs: 18,
        init: function (r, b) {
          return r === b ? 1 << b : 0;
        },
        goal: function (r, b) {
          return !r || r === b ? 1 << b : 0;
        },
        pos: circle(),
        links: star,
        H: 416,
      });
      o.step(
        'Each GPU sends its block to the root. All blocks arrive on the links of one GPU.',
        function (A) {
          each(7, function (i) {
            A.send(i + 1, 0, i + 1, 'set');
          });
        },
      );
      return o;
    };
    return S;
  })();

  var col = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)'];
  var RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
  function ease(t) {
    return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  }
  function pop(k) {
    var n = 0;
    while (k) {
      n += k & 1;
      k >>= 1;
    }
    return n;
  }

  /* player: one clock and one button for each figure */
  function player(fig, dur, draw, still) {
    var btn = fig.querySelector('.pbtn'),
      on = !RM,
      vis = false,
      t = RM ? still : 0,
      last = 0,
      raf = 0;
    function label() {
      btn.innerHTML = on
        ? '<span aria-hidden="true">❚❚</span> Pause'
        : '<span aria-hidden="true">▶</span> Play';
    }
    function tick(n) {
      raf = 0;
      if (!on || !vis) return;
      if (last) t = (t + Math.min(n - last, 100)) % dur;
      last = n;
      draw(t);
      raf = requestAnimationFrame(tick);
    }
    function go() {
      if (on && vis && !raf) {
        last = 0;
        raf = requestAnimationFrame(tick);
      }
    }
    btn.onclick = function () {
      on = !on;
      label();
      go();
    };
    label();
    draw(t);
    if ('IntersectionObserver' in window)
      new IntersectionObserver(
        function (e) {
          vis = e[e.length - 1].isIntersecting;
          go();
        },
        { rootMargin: '80px' },
      ).observe(fig);
    else {
      vis = true;
      go();
    }
    return {
      pause: function () {
        if (on) {
          on = false;
          label();
        }
      },
      set: function (x) {
        t = x;
      },
    };
  }

  /* collective animations */
  function cellArt(x, y, s, k, o, b) {
    var h = '<rect x="' + x + '" y="' + y + '" width="' + s + '" height="' + s + '" rx="3" class="cell"/>';
    if (o.R <= 4 || o.solid) {
      if (k) {
        if (o.ag || o.solid || (o.id === 'arLL' && b < 4))
          h +=
            '<rect x="' +
            (x + 2) +
            '" y="' +
            (y + 2) +
            '" width="' +
            (s - 4) +
            '" height="' +
            (s - 4) +
            '" rx="2" style="fill:' +
            col[Math.log2(k)] +
            '"/>';
        else {
          var w = (s - 4) / o.R;
          for (var r = 0; r < o.R; r++)
            if ((k >> r) & 1)
              h +=
                '<rect x="' +
                (x + 2 + r * w) +
                '" y="' +
                (y + 2) +
                '" width="' +
                (w - 0.8) +
                '" height="' +
                (s - 4) +
                '" style="fill:' +
                col[r] +
                '"/>';
        }
      }
    } else {
      if (k) {
        var f = o.ag ? 1 : pop(k) / o.R,
          H = (s - 3) * f;
        h +=
          '<rect x="' +
          (x + 1.5) +
          '" y="' +
          (y + s - 1.5 - H) +
          '" width="' +
          (s - 3) +
          '" height="' +
          H +
          '" rx="1.5" class="' +
          (f === 1 ? 'full' : 'part') +
          '"/>';
      }
      h +=
        '<text x="' +
        (x + s / 2) +
        '" y="' +
        (y + s / 2 + 3.6) +
        '" text-anchor="middle" class="' +
        (k ? 'cn' : 'cn off') +
        '">' +
        b +
        '</text>';
    }
    return h;
  }
  function geo(o) {
    var big = o.R > 4 && !o.solid,
      rg = o.rg || 0,
      cs = o.cs || 26,
      p = big ? cs + 2 : cs + 3,
      cols = o.cols || o.B,
      rows = Math.ceil(o.B / cols),
      w = o.bw || cols * p + (big ? 8 : 14),
      head = big ? 24 : 36;
    return {
      cs: cs,
      w: w,
      h: head + rows * p + (rows - 1) * rg + 6,
      c: function (r, b) {
        var q = o.pos[r],
          x0 = q[0] + (w - cols * p + (p - cs)) / 2;
        return [x0 + (b % cols) * p, q[1] + head + Math.floor(b / cols) * (p + rg)];
      },
    };
  }
  function clip(c, d, w, h) {
    var dx = d[0] - c[0],
      dy = d[1] - c[1],
      s = Math.min(dx ? w / 2 / Math.abs(dx) : 9, dy ? h / 2 / Math.abs(dy) : 9);
    return [c[0] + dx * s, c[1] + dy * s];
  }
  function qb(a, c, b) {
    var p = [];
    for (var i = 0; i <= 16; i++) {
      var t = i / 16;
      p.push([
        (1 - t) * (1 - t) * a[0] + 2 * t * (1 - t) * c[0] + t * t * b[0],
        (1 - t) * (1 - t) * a[1] + 2 * t * (1 - t) * c[1] + t * t * b[1],
      ]);
    }
    return p;
  }
  function along(p, f) {
    var L = [0],
      i;
    for (i = 1; i < p.length; i++) L[i] = L[i - 1] + Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]);
    var d = f * L[L.length - 1];
    for (i = 1; i < p.length - 1 && L[i] < d; i++);
    var g = L[i] - L[i - 1] ? (d - L[i - 1]) / (L[i] - L[i - 1]) : 1;
    return [p[i - 1][0] + (p[i][0] - p[i - 1][0]) * g, p[i - 1][1] + (p[i][1] - p[i - 1][1]) * g];
  }
  function anim(fig) {
    var o = SC[fig.dataset.an](),
      g = geo(o),
      svg = fig.querySelector('svg'),
      cap = fig.querySelector('.acap'),
      bar = fig.querySelector('.abar');
    function ctr(r) {
      return [o.pos[r][0] + g.w / 2, o.pos[r][1] + g.h / 2];
    }
    function arc(a, b, k) {
      var y = o.pos[a][1] + (k ? g.h : 0),
        A = [ctr(a)[0], y],
        B = [ctr(b)[0], y];
      return qb(A, [(A[0] + B[0]) / 2, y + (k ? 1 : -1) * (40 + Math.abs(A[0] - B[0]) * 0.22)], B);
    }
    var s = '';
    (o.frames || []).forEach(function (f) {
      s +=
        '<rect x="' +
        f.x +
        '" y="' +
        f.y +
        '" width="' +
        f.w +
        '" height="' +
        f.h +
        '" rx="8" class="frame"/><text x="' +
        (f.x + 12) +
        '" y="' +
        (f.y + 19) +
        '" class="tb">' +
        f.t +
        '</text>';
    });
    (o.links || []).forEach(function (l) {
      var a = clip(ctr(l[0]), ctr(l[1]), g.w + 8, g.h + 8),
        b = clip(ctr(l[1]), ctr(l[0]), g.w + 8, g.h + 8);
      s +=
        '<line x1="' +
        a[0] +
        '" y1="' +
        a[1] +
        '" x2="' +
        b[0] +
        '" y2="' +
        b[1] +
        '" class="lk"' +
        (o.arrow ? ' marker-end="url(#arm)"' : '') +
        '/>';
    });
    (o.arcs || []).forEach(function (l) {
      s += '<polyline points="' + arc(l[0], l[1], l[2]).join(' ') + '" class="lk"/>';
    });
    (o.pl || []).forEach(function (l) {
      s +=
        '<line x1="' +
        (o.pos[l[0]][0] + g.w) +
        '" y1="' +
        ctr(l[0])[1] +
        '" x2="' +
        o.pos[l[1]][0] +
        '" y2="' +
        ctr(l[1])[1] +
        '" class="lk"/>';
    });
    var nh = (o.hubs || []).filter(function (h) {
      return h.net;
    })[0];
    if (o.vl)
      o.pos.forEach(function (p, r) {
        var c = ctr(r)[0],
          h = o.hubs.filter(function (h) {
            return !h.net && c > h.x && c < h.x + h.w;
          })[0];
        s += '<line x1="' + c + '" y1="' + p[1] + '" x2="' + c + '" y2="' + (h.y + h.h) + '" class="lk"/>';
      });
    if (o.vr)
      o.pos.forEach(function (p, r) {
        var c = ctr(r)[0],
          h = o.hubs[1 + (r % 3)];
        s += '<line x1="' + c + '" y1="' + (p[1] + g.h) + '" x2="' + c + '" y2="' + h.y + '" class="lk"/>';
        if (r < 3) s += '<line x1="' + c + '" y1="' + p[1] + '" x2="' + c + '" y2="80" class="lk"/>';
      });
    if (o.vn)
      o.pos.forEach(function (p, r) {
        s +=
          '<line x1="' +
          ctr(r)[0] +
          '" y1="' +
          (p[1] + g.h) +
          '" x2="' +
          ctr(r)[0] +
          '" y2="' +
          nh.y +
          '" class="lk"/>';
      });
    (o.hubs || []).forEach(function (h) {
      s +=
        '<rect x="' +
        h.x +
        '" y="' +
        h.y +
        '" width="' +
        h.w +
        '" height="' +
        h.h +
        '" rx="6" class="' +
        (h.net ? 'dst' : 'cl') +
        '"/><text x="' +
        (h.rail ? h.x + 8 : h.net ? h.x + 2 : h.x + h.w / 2) +
        '" y="' +
        (h.net && !h.rail ? h.y + h.h + 17 : h.y + h.h / 2 + 4) +
        '"' +
        (h.net ? '' : ' text-anchor="middle"') +
        ' class="ti">' +
        h.t +
        '</text>';
    });
    if (o.mid)
      s +=
        '<text x="235" y="140" text-anchor="middle" class="tb">' +
        o.mid[0] +
        '</text><text x="235" y="160" text-anchor="middle" class="ti">' +
        o.mid[1] +
        '</text>';
    (o.notes || []).forEach(function (n) {
      s += '<text x="' + n[0] + '" y="' + n[1] + '" text-anchor="middle" class="ti">' + n[2] + '</text>';
    });
    s += '<g class="hop"></g>';
    o.pos.forEach(function (p, r) {
      s +=
        '<rect x="' +
        p[0] +
        '" y="' +
        p[1] +
        '" width="' +
        g.w +
        '" height="' +
        g.h +
        '" rx="6" class="gpu"/><text x="' +
        (p[0] + g.w / 2) +
        '" y="' +
        (p[1] + 16) +
        '" text-anchor="middle" class="tb">' +
        (o.names ? o.names[r] : 'GPU ' + r) +
        '</text>';
      if (o.R <= 4 || o.solid)
        for (var b = 0; b < o.B; b++) {
          if (o.hide && o.hide(r, b)) continue;
          var q = g.c(r, b);
          s +=
            '<text x="' +
            (q[0] + g.cs / 2) +
            '" y="' +
            (q[1] - 4) +
            '" text-anchor="middle" class="bh">' +
            (o.heads ? o.heads[b] : b) +
            '</text>';
        }
    });
    svg.innerHTML = s + '<g class="cells"></g><g class="toks"></g>';
    var cells = svg.querySelector('.cells'),
      toks = svg.querySelector('.toks'),
      hop = svg.querySelector('.hop');
    var tl = [{ k: 'start', d: 1300 }];
    o.steps.forEach(function (x, i) {
      tl.push({
        k: 'step',
        i: i,
        m: x.m.some(function (m) {
          return m.p || m.p0;
        })
          ? 2500
          : 1900,
        d: 0,
      });
      tl[i + 1].d = tl[i + 1].m + 700;
    });
    tl.push({ k: 'end', d: 2300 });
    var total = tl.reduce(function (a, x) {
      return a + x.d;
    }, 0);
    bar.innerHTML = o.steps
      .map(function () {
        return '<i></i>';
      })
      .join('');
    var key = fig.dataset.an.slice(0, 2);
    if (fig.dataset.an === 'aaPxn') key = 'px';
    var goal = {
        ar: 'Each GPU has the complete result.',
        ag: 'Each GPU has the blocks of all GPUs.',
        rs: 'Each GPU has its own complete block.',
        br: 'Each GPU has the data of the root.',
        gv: 'Each GPU has the data of both roots.',
        rd: 'The root has the complete sum.',
        aa: 'Each GPU has one block from each GPU.',
        px: 'Each GPU of node 1 has one block from each GPU of node 0.',
        sc: 'Each GPU has its own block.',
        ga: 'The root has the blocks of all GPUs.',
      }[key],
      first = {
        ar: 'Each GPU has a full input. Each color is the data of one GPU.',
        ag: 'Each GPU has one block.',
        rs: 'Each GPU has a full input.',
        br: 'Only the root has the data.',
        gv: 'GPU 0 and GPU 2 each have data for all GPUs.',
        rd: 'Each GPU has a full input. Each color is the data of one GPU.',
        aa: 'Each GPU has one block for each GPU.',
        px: 'Each GPU of node 0 has one block for each GPU of node 1.',
        sc: 'The root has one block for each GPU.',
        ga: 'Each GPU has one block.',
      }[key];
    var curS = -1,
      curC = '',
      nodes = [];
    function showCells(i) {
      if (i === curS) return;
      var pr = curS >= 0 && i === curS + 1 ? o.states[curS] : null;
      curS = i;
      var h = '';
      o.states[i].forEach(function (st, r) {
        st.forEach(function (k, b) {
          if (o.hide && o.hide(r, b)) return;
          var q = g.c(r, b);
          h += cellArt(q[0], q[1], g.cs, k, o, b);
          if (pr && pr[r][b] !== k && k)
            h +=
              '<rect x="' +
              (q[0] - 1.5) +
              '" y="' +
              (q[1] - 1.5) +
              '" width="' +
              (g.cs + 3) +
              '" height="' +
              (g.cs + 3) +
              '" rx="4" class="fresh"/>';
        });
      });
      cells.innerHTML = h;
    }
    function showCap(id, n, t) {
      if (id === curC) return;
      curC = id;
      cap.innerHTML =
        '<b>' + (n ? 'Step ' + n + ' of ' + o.steps.length : id === 'start' ? 'Start' : 'End') + '</b> ' + t;
      [].forEach.call(bar.children, function (e, j) {
        e.className = (n && j < n - 1) || id === 'end' ? 'done' : n && j === n - 1 ? 'now' : '';
      });
      hop.innerHTML = '';
      if (o.hops && n) {
        var d = o.hops[n - 1] * o.dir,
          h = '';
        for (var r = 0; r < o.R; r++) {
          var z = (r + d + o.R) % o.R,
            a = clip(ctr(r), ctr(z), g.w + 4, g.h + 4),
            b = clip(ctr(z), ctr(r), g.w + 10, g.h + 10);
          h +=
            '<line x1="' +
            a[0] +
            '" y1="' +
            a[1] +
            '" x2="' +
            b[0] +
            '" y2="' +
            b[1] +
            '" class="lk on" marker-end="url(#arc)"/>';
        }
        hop.innerHTML = h;
      }
    }
    function load(i) {
      toks.innerHTML = '';
      nodes = o.steps[i].m.map(function (m) {
        var cs = g.cs,
          A = m.a && g.c(m.a[0], m.a[1]),
          Z = m.z && g.c(m.z[0], m.z[1]),
          a = A ? [A[0] + cs / 2, A[1] + cs / 2] : m.p0,
          z = Z ? [Z[0] + cs / 2, Z[1] + cs / 2] : m.p,
          p = [a, z];
        if (m.via && m.via.arc !== undefined) p = [a].concat(arc(m.a[0], m.z[0], m.via.arc), [z]);
        if (m.via && m.via.sw) p = [a, [a[0], 63], [z[0], 63], z];
        if (m.via && m.via.rail !== undefined) {
          var hy = o.hubs[1 + m.via.rail];
          p = [a, [a[0], hy.y + hy.h / 2], [z[0], hy.y + hy.h / 2], z];
        }
        if (m.via && m.via.net) {
          var ny = nh.y + nh.h / 2;
          p = [a, [a[0], ny], [z[0], ny], z];
        }
        var e = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        e.setAttribute('class', 'tok');
        e.innerHTML = cellArt(-cs / 2, -cs / 2, cs, m.k, o, (m.a || m.z)[1]);
        toks.appendChild(e);
        return { e: e, p: p, a: m.t0, z: m.t1 };
      });
    }
    var loaded = -1;
    player(
      fig,
      total,
      function (t) {
        var i = 0;
        while (i < tl.length - 1 && t >= tl[i].d) {
          t -= tl[i].d;
          i++;
        }
        var x = tl[i];
        if (x.k !== 'step') {
          if (loaded >= 0) {
            toks.innerHTML = '';
            loaded = -1;
          }
          if (x.k === 'start') curS = -1;
          showCells(x.k === 'start' ? 0 : o.steps.length);
          return showCap(x.k, 0, x.k === 'start' ? first : goal);
        }
        showCap('s' + x.i, x.i + 1, o.steps[x.i].c);
        if (t < x.m) {
          if (loaded !== x.i) {
            load(x.i);
            loaded = x.i;
          }
          showCells(x.i);
          nodes.forEach(function (n) {
            var f = (t / x.m - n.a) / (n.z - n.a),
              q = along(n.p, ease(Math.max(0, Math.min(1, f))));
            n.e.style.display = f < 0 || f > 1 ? 'none' : '';
            n.e.setAttribute('transform', 'translate(' + q[0].toFixed(1) + ',' + q[1].toFixed(1) + ')');
          });
        } else {
          if (loaded >= 0) {
            toks.innerHTML = '';
            loaded = -1;
          }
          showCells(x.i + 1);
        }
      },
      1300 + 900,
    );
  }
  document.querySelectorAll('[data-an]').forEach(anim);

  /* P2P rounds and channels */
  (function () {
    var f = $('p2pFig');
    if (!f) return;
    var svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      B = [0, 16, 8, 24, 4, 20, 12, 28],
      T = 1100,
      was = -1;
    player(
      f,
      T * 11,
      function (t) {
        var k = Math.floor(t / T);
        if (k > 8) k = 8;
        if (k === was) return;
        was = k;
        cap.innerHTML =
          k < 8
            ? '<b>Round ' +
              k +
              '</b> ' +
              (k
                ? 'GPU r sends to GPU r + ' + k + ', on channels ' + B[k] + ' to ' + (B[k] + 3) + '.'
                : 'Each GPU copies its own block, on channels 0 to 3.')
            : '<b>All rounds</b> In a real call, the 8 rounds run at the same time.';
        var h =
            '<text x="30" y="16" class="tb">Receiver</text><text x="278" y="16" class="tb">Channel</text><text transform="translate(10,150) rotate(-90)" text-anchor="middle" class="tb">Sender</text>',
          i,
          j,
          d;
        function c(x, y, d) {
          var on = d === k || k === 8;
          return (
            '<rect x="' +
            x +
            '" y="' +
            y +
            '" width="22" height="22" rx="3" class="' +
            (d > k ? 'cell' : on ? 'pd' : 'cell') +
            '"/>' +
            (d <= k
              ? '<text x="' +
                (x + 11) +
                '" y="' +
                (y + 15) +
                '" text-anchor="middle" class="cn"' +
                (on ? ' style="fill:var(--paper)"' : '') +
                '>' +
                d +
                '</text>'
              : '')
          );
        }
        for (i = 0; i < 8; i++) {
          h +=
            '<text x="' +
            (43 + i * 25) +
            '" y="36" text-anchor="middle" class="ts">' +
            i +
            '</text><text x="22" y="' +
            (57 + i * 25) +
            '" text-anchor="middle" class="ts">' +
            i +
            '</text>';
          for (j = 0; j < 8; j++) h += c(32 + j * 25, 42 + i * 25, (j - i + 8) % 8);
        }
        for (i = 0; i < 32; i++) {
          d = B.indexOf(i - (i % 4));
          h += c(278 + (i % 8) * 25, 42 + Math.floor(i / 8) * 50, d);
          h +=
            '<text x="' +
            (289 + (i % 8) * 25) +
            '" y="' +
            (36 + Math.floor(i / 8) * 50) +
            '" text-anchor="middle" class="ts">' +
            i +
            '</text>';
        }
        svg.innerHTML = h;
      },
      T * 9,
    );
  })();

  /* race */
  (function () {
    var f = $('raceFig');
    if (!f) return;
    var svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      D = {},
      T = 5200,
      was = -1,
      X = 152,
      W = 580,
      A = 2600,
      R = [
        ['h2', 0],
        ['h2', 8],
        ['h2', 11],
        ['h2', 16],
        ['h2', 20],
        ['h16', 0],
        ['h16', 12],
        ['h16', 18],
        ['h16', 24],
      ],
      K = ['Ring/LL', 'Ring/LL128', 'Ring/Simple', 'Tree/LL', 'Tree/LL128', 'Tree/Simple', 'NVLSTree/Simple'],
      c3 = function (k) {
        return /^Ring/.test(k) ? 0 : /^Tree/.test(k) ? 1 : 2;
      };
    MODEL.forEach(function (s) {
      D[s.id] = s;
    });
    function sz(i) {
      var l = i + 10;
      return Math.pow(2, l % 10) + ' ' + ['', 'KiB', 'MiB', 'GiB'][Math.floor(l / 10)];
    }
    function us(x) {
      return x >= 1e6
        ? (x / 1e6).toFixed(2) + ' s'
        : x >= 1e4
          ? (x / 1e3).toFixed(1) + ' ms'
          : x >= 1e3
            ? (x / 1e3).toFixed(2) + ' ms'
            : x >= 100
              ? x.toFixed(0) + ' µs'
              : x.toFixed(1) + ' µs';
    }
    player(
      f,
      T * R.length,
      function (t) {
        var i = Math.floor(t / T) % R.length,
          s = D[R[i][0]],
          z = R[i][1],
          c = s.d.ar.c,
          o = K.map(function (k) {
            return [c[k][z], k];
          }).sort(function (a, b) {
            return a[0] - b[0];
          }),
          w = o[0][0],
          el = (Math.min(t - i * T, A + 1300) / A) * w,
          h = '';
        if (i !== was) {
          was = i;
          cap.innerHTML =
            '<b>' +
            s.n +
            ', ' +
            sz(z) +
            '</b> ' +
            o[0][1] +
            ' wins with ' +
            us(w) +
            '. Next is ' +
            o[1][1] +
            ' with ' +
            us(o[1][0]) +
            '.';
        }
        K.forEach(function (k, r) {
          var y = 14 + r * 40,
            v = c[k][z],
            lt = Math.min(1, c[k][0] / v),
            p = Math.min(1, el / v),
            q = col[c3(k)],
            win = k === o[0][1],
            dn = p >= 1;
          h +=
            '<text x="14" y="' +
            (y + 18) +
            '" class="' +
            (win && dn ? 'tb' : 'ti') +
            '">' +
            k +
            '</text><rect x="' +
            X +
            '" y="' +
            y +
            '" width="' +
            W +
            '" height="27" rx="4" class="cell"/>';
          h +=
            '<rect x="' +
            X +
            '" y="' +
            y +
            '" width="' +
            (W * Math.min(p, lt)).toFixed(1) +
            '" height="27" rx="4" style="fill:color-mix(in srgb,' +
            q +
            ' 28%,var(--paper))"/>';
          if (p > lt)
            h +=
              '<rect x="' +
              (X + W * lt).toFixed(1) +
              '" y="' +
              y +
              '" width="' +
              (W * (p - lt)).toFixed(1) +
              '" height="27" rx="4" style="fill:' +
              q +
              '"/>';
          if (win && dn)
            h +=
              '<rect x="' +
              X +
              '" y="' +
              y +
              '" width="' +
              W +
              '" height="27" rx="4" fill="none" style="stroke:var(--ink);stroke-width:2"/>';
          h +=
            '<text x="846" y="' +
            (y + 18) +
            '" text-anchor="end" class="' +
            (win && dn ? 'tb' : 'ts') +
            '">' +
            us(v) +
            (dn ? '' : ' · ' + Math.floor(p * 100) + '%') +
            '</text>';
        });
        svg.innerHTML = h;
      },
      T * 3 + 3800,
    );
  })();
  /* link use: one small figure for each algorithm */
  (function () {
    var H = 371,
      B = 722,
      N4 = 48,
      F = {
        lkArRing: [
          ['H100, 1 node', H, 1.75, 0, 206],
          ['H100, 16 nodes', H, 1.736, 0.248, 194],
          ['B200, 16 nodes', B, 1.736, 0.248, 194],
        ],
        lkArTree: [
          ['H100, 2 nodes', H, 1.75, 0.125, 141],
          ['H100, 16 nodes', H, 1.75, 0.25, 122],
          ['B200, 16 nodes', B, 1.75, 0.25, 82],
        ],
        lkAgRing: [
          ['H100, 1 node', H, 0.875, 0, 411],
          ['H100, 16 nodes', H, 0.868, 0.124, 387],
          ['B200, 16 nodes', B, 0.868, 0.124, 387],
        ],
        lkBrRing: [
          ['H100, 1 node', H, 1, 0, 360],
          ['H100, 16 nodes', H, 0.875, 0.125, 384],
          ['B200, 16 nodes', B, 0.875, 0.125, 384],
        ],
        lkAaPxn: [
          ['Without PXN, H100', H, 0.055, 0.9375],
          ['With PXN, H100', H, 0.875, 0.9375],
          ['With PXN, B200', B, 0.875, 0.9375],
        ],
        lkScRoot: [
          ['1 node', H, 0.875, 0],
          ['16 nodes, without PXN', H, 0.055, 0.9375],
          ['16 nodes, with PXN', H, 0.875, 0.117],
        ],
        lkGaRoot: [
          ['1 node', H, 0.875, 0],
          ['16 nodes, H100', H, 0.055, 0.9375],
          ['16 nodes, B200', B, 0.055, 0.9375],
        ],
      };
    function r3(x) {
      return String(+x.toFixed(3));
    }
    Object.keys(F).forEach(function (id) {
      var f = $(id);
      if (!f) return;
      var svg = f.querySelector('svg'),
        cap = f.querySelector('.acap'),
        C = F[id].map(function (c) {
          var a = c[2] / c[1],
            b = c[3] / N4;
          return {
            n: c[0],
            v: [c[1], N4],
            x: [c[2], c[3]],
            t: [a, b],
            m: Math.max(a, b),
            w: c[3] && b >= a ? 1 : 0,
            p: c[4],
          };
        }),
        M = Math.max.apply(
          0,
          C.map(function (c) {
            return c.m;
          }),
        ),
        R = 4600,
        was = '',
        nw = null;
      player(
        f,
        R + 3400,
        function (t) {
          var now = (t / R) * M,
            h = '',
            dn = 0,
            w = f.clientWidth < 600;
          if (w !== nw) {
            nw = w;
            svg.setAttribute('viewBox', w ? '0 0 288 ' + C.length * 178 : '0 0 860 174');
            svg.style.minWidth = w ? '0' : '';
          }
          C.forEach(function (c, i) {
            var X = 14 + (w ? 0 : i * 286),
              W = 260,
              S = W / M,
              k = now >= c.m;
            if (k) dn++;
            if (w) h += '<g transform="translate(0 ' + i * 178 + ')">';
            h += '<text x="' + X + '" y="18" class="tb">' + c.n + '</text>';
            ['NVLink', 'NIC'].forEach(function (nm, j) {
              var y = 32 + j * 52,
                e = c.t[j] * S,
                p = Math.min(c.t[j], now) * S,
                q = c.m * S,
                idle = q - e;
              if (j && !c.t[1]) {
                h += '<text x="' + X + '" y="' + (y + 11) + '" class="ts">NIC: not used</text>';
                return;
              }
              h +=
                '<text x="' +
                X +
                '" y="' +
                (y + 11) +
                '" class="ti">' +
                nm +
                '</text><text x="' +
                (X + W) +
                '" y="' +
                (y + 11) +
                '" text-anchor="end" class="ts">' +
                r3(c.x[j]) +
                ' × size at ' +
                c.v[j] +
                ' GB/s</text>';
              h +=
                '<rect x="' +
                X +
                '" y="' +
                (y + 17) +
                '" width="' +
                q.toFixed(1) +
                '" height="20" rx="4" class="cell" stroke-dasharray="3 3"/><rect x="' +
                X +
                '" y="' +
                (y + 17) +
                '" width="' +
                e.toFixed(1) +
                '" height="20" rx="4" style="fill:color-mix(in srgb,var(' +
                (j ? '--s1' : '--s2') +
                ') 18%,var(--paper))"/><rect x="' +
                X +
                '" y="' +
                (y + 17) +
                '" width="' +
                p.toFixed(1) +
                '" height="20" rx="4" style="fill:var(' +
                (j ? '--s1' : '--s2') +
                ')"/>';
              if (now >= c.t[j] && idle > 88)
                h +=
                  '<text x="' +
                  (X + e + idle / 2).toFixed(1) +
                  '" y="' +
                  (y + 31) +
                  '" text-anchor="middle" class="ts">waits ' +
                  Math.min(99, Math.round((idle / q) * 100)) +
                  '%</text>';
            });
            h +=
              '<text x="' +
              X +
              '" y="148" class="' +
              (k ? 'tb' : 'ts') +
              '">' +
              (k ? (c.w ? 'The NIC' : 'NVLink') + ' sets the time' : 'in progress') +
              '</text><text x="' +
              X +
              '" y="166" class="ts">' +
              (k
                ? 'Links permit ' + Math.round(1 / c.m) + ' GB/s' + (c.p ? '. Model: ' + c.p + ' GB/s' : '')
                : '') +
              '</text>' +
              (w ? '</g>' : '');
          });
          svg.innerHTML = h;
          var s = dn === C.length ? 'd' : 'r';
          if (s !== was) {
            was = s;
            cap.innerHTML =
              s === 'd'
                ? '<b>Complete.</b> In each case, the link with the longer bar sets the time.'
                : '<b>The two links work at the same time.</b> Each bar fills at the speed of its link.';
          }
        },
        R + 1500,
      );
    });
  })();

  /* quiz */

  /* Puzzles */
  const PUZZLES = [
    {
      id: 'n5',
      kind: 'mc',
      answer: '0',
      q: 'Why does NCCL use two trees at the same time?',
      options: [
        'An inner node of one tree is a leaf of the other, so all links work',
        'The second tree is a copy for errors',
        'One tree adds and the other tree copies',
        'Each protocol needs its own tree',
      ],
      read: 'Read: <a href="#allreduce">AllReduce</a>',
      why: '<p>With one tree, the leaves do little work. With two mirrored trees, each tree carries half of the data, and the load on the nodes is almost equal.</p>',
    },
    {
      id: 'n7',
      kind: 'num',
      answer: '6',
      q: 'PAT does an AllGather on 64 nodes with one GPU in each node. How many different hop distances does it use?',
      tol: 0.0,
      unit: 'distances',
      read: 'Read: <a href="#allgather">AllGather</a>',
      why: '<p>log₂(64) = 6. The distances are 32, 16, 8, 4, 2, and 1.</p>',
    },
    {
      id: 'n8',
      kind: 'num',
      answer: '8',
      q: 'A Ring / LL AllReduce of 256 KiB runs on 8 GPUs. Each channel has 512 threads, and the threshold is 8 × N bytes for each thread. How many channels does the rule keep?',
      tol: 0.0,
      unit: 'channels',
      read: 'Read: <a href="#channels">Channels and chunks</a>',
      why: '<p>The threshold is 64 bytes. One channel needs 512 × 64 = 32 KiB. 256 KiB / 32 KiB = 8 channels.</p>',
    },
    {
      id: 'n12',
      kind: 'mc',
      answer: '1',
      q: 'You set NCCL_ALGO=allreduce:tree and call ncclBroadcast with 4 KiB. Which algorithm does NCCL use?',
      options: [
        'Tree, because NCCL_ALGO selects it',
        'Ring, because it is the only general algorithm for Broadcast',
        'NVLS, because the switch can copy',
        'PAT, because it is a tree',
      ],
      read: 'Read: <a href="#broadcast">Broadcast</a>',
      why: '<p>The setting applies only to AllReduce. Also, the cost table permits only the ring for Broadcast and Reduce.</p>',
    },
    {
      id: 'n13',
      kind: 'num',
      answer: '6',
      q: 'A chain Broadcast has 4 chunks and 4 GPUs. One step moves a chunk one GPU further. After how many steps do all GPUs have all chunks?',
      tol: 0.0,
      unit: 'steps',
      read: 'Read: <a href="#broadcast">Broadcast</a>',
      why: '<p>The first chunk needs 3 steps. Each of the 3 other chunks arrives one step later. 3 + 3 = 6.</p>',
    },
    {
      id: 'n14',
      kind: 'mc',
      answer: '2',
      q: 'The model gives a small Reduce on 16 HGX H100 nodes 353 µs, and a small AllReduce 57 µs. Why?',
      options: [
        'An AllReduce sends fewer bytes',
        'A Reduce cannot use LL',
        'The Reduce chain goes through 128 GPUs, and the AllReduce can use a tree',
        'A Reduce must wait for a CPU proxy, and an AllReduce does not',
      ],
      read: 'Read: <a href="#reduce">Reduce</a>',
      why: '<p>Reduce has only the ring. The model counts one step for each rank. Tree / LL needs only a few network steps.</p>',
    },
    {
      id: 'n15',
      kind: 'mc',
      answer: '0',
      q: 'Four broadcasts are in one group. Two have root 0, and two have root 5. What does NCCL do?',
      options: [
        'It runs them in one AllGatherV kernel on the ring',
        'It runs four chains, one after the other',
        'It changes them to sends and receives',
        'It returns an error',
      ],
      read: 'Read: <a href="#broadcast">Broadcast</a>',
      why: '<p>There is more than one root in the group, and no broadcast has its own configuration. If all roots are the same, NCCL uses the normal chain.</p>',
    },
    {
      id: 'n16',
      kind: 'num',
      answer: '9.92',
      q: 'An AlltoAll runs on 32 nodes with 8 GPUs each. Each block has 2 MB. Each GPU has 50 GB/s to the network. What is the lower limit for the network time?',
      tol: 0.1,
      unit: 'ms',
      read: 'Read: <a href="#alltoall">AlltoAll</a>',
      why: '<p>(256 − 8) × 2 MB = 496 MB. 496 MB / 50 GB/s = 9.92 ms.</p>',
    },
    {
      id: 'n17',
      kind: 'mc',
      answer: '3',
      q: 'GPU 1 on node 0 sends a block to GPU 6 on node 1. PXN is on, and each GPU has its own NIC. Which way does the block go?',
      options: [
        'GPU 1, NIC 1, NIC 6, GPU 6',
        'GPU 1, CPU memory, NIC 1, GPU 6',
        'GPU 1, NIC 1, NIC 1, GPU 1 of node 1, GPU 6',
        'GPU 1, GPU 6 of node 0, NIC 6, NIC 6, GPU 6 of node 1',
      ],
      read: 'Read: <a href="#alltoall">AlltoAll</a>',
      why: '<p>NVLink changes the rail in the first node. The network part then stays on rail 6.</p>',
    },
    {
      id: 'n18',
      kind: 'mc',
      answer: '2',
      q: 'Each block of an AlltoAll has 4 KiB. The peers are on different nodes. Which protocol does the P2P engine use by default?',
      options: [
        'LL, because the block is small',
        'LL128, because it is between LL and Simple',
        'Simple, because the network buffers have no LL area',
        'The protocol with the lowest time in the cost table',
      ],
      read: 'Read: <a href="#p2p">The point-to-point engine</a>',
      why: '<p>The LL rule applies only to peers on NVLink. There is no cost table for sends and receives.</p>',
    },
    {
      id: 'n19',
      kind: 'mc',
      answer: '1',
      q: 'Which change can make a large Scatter faster?',
      options: [
        'More channels on the GPUs that are not the root',
        'More link bandwidth on the root',
        'A multicast write',
        'A different value for NCCL_ALGO',
      ],
      read: 'Read: <a href="#scatter">Scatter</a>',
      why: '<p>All bytes leave from the root. Multicast does not help, because each GPU gets a different block. NCCL_ALGO has no effect on Scatter.</p>',
    },
    {
      id: 'n20',
      kind: 'mc',
      answer: '0',
      q: 'The figure shows block 3 on GPU 1 during a Ring AllReduce with 4 GPUs. The block has two contributions. Which step just ended?',
      fig: '<svg aria-label="GPU 1 with four blocks. Blocks 0, 1 and 2 are in their state after the step. Block 3 has the colors of GPU 0 and GPU 1." role="img" viewBox="0 0 860 130"><g id="q12g"></g></svg>',
      options: [
        'The first reduce step',
        'The second reduce step',
        'The last reduce step',
        'The first copy step',
      ],
      read: 'Read: <a href="#allreduce">AllReduce</a>',
      why: '<p>In the first step, GPU 0 sends block 3 to GPU 1. GPU 1 adds its own data. The next step moves this partial sum to GPU 2.</p>',
    },
  ];
  (function () {
    const KEY = 'nccl-internals-2-rings-trees-and-pairs:puzzles';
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
