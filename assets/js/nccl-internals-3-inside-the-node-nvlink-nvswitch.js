/* NCCL Internals - 3: NVLink and NVSwitch Inside the Node
 * Figures, calculators and puzzles for _posts/2026-12-28-nccl-internals-3-inside-the-node-nvlink-nvswitch.md.
 * Each block below fills one container of the post. */
(function () {
  'use strict';
  /* Output of the NCCL 2.32.7 tuning code: predicted time in µs for 25 sizes, from 1 KiB to 16 GiB. */
  const MODEL = [
    {
      id: 'h1',
      n: 'HGX H100, 1 node',
      r: 8,
      d: {
        ar: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
          ],
        },
        arS: {
          w: [
            'AGxLLMC_R',
            'AGxLLMC_R',
            'AGxLLMC_R',
            'AGxLLMC_R',
            'AGxLLMC_R',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
          ],
        },
        ag: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        agS: {
          w: [
            'LLMC',
            'LLMC',
            'LLMC',
            'LLMC',
            'LLMC',
            'LLMC',
            'LLMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
          ],
        },
        rs: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rsS: {
          w: [
            'LL',
            'LL',
            'LL',
            'LL',
            'LL',
            'LL',
            'LL',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
          ],
        },
        bc: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rd: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
      },
    },
    {
      id: 'h2',
      n: 'HGX H100, 2 nodes',
      r: 16,
      d: {
        ar: {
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
        },
        ag: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rs: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        bc: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rd: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
      },
    },
    {
      id: 'h16',
      n: 'HGX H100, 16 nodes',
      r: 128,
      d: {
        ar: {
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
        },
        ag: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rs: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        bc: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rd: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
      },
    },
    {
      id: 'b1',
      n: 'HGX B200, 1 node',
      r: 8,
      d: {
        ar: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
          ],
        },
        arS: {
          w: [
            'AGxLLMC_R',
            'AGxLLMC_R',
            'AGxLLMC_R',
            'AGxLLMC_R',
            'AGxLLMC_R',
            'AGxLLMC_R',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
          ],
        },
        ag: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        agS: {
          w: [
            'LL',
            'LL',
            'LLMC',
            'LLMC',
            'LLMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
            'TmaSTMC',
          ],
        },
        rs: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rsS: {
          w: [
            'LL',
            'LL',
            'LL',
            'LL',
            'LL',
            'LL',
            'LL',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
          ],
        },
        bc: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rd: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
      },
    },
    {
      id: 'b2',
      n: 'HGX B200, 2 nodes',
      r: 16,
      d: {
        ar: {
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
        },
        ag: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rs: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        bc: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rd: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
      },
    },
    {
      id: 'b16',
      n: 'HGX B200, 16 nodes',
      r: 128,
      d: {
        ar: {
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
            'NVLSTree/Simple',
            'NVLSTree/Simple',
          ],
        },
        ag: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rs: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        bc: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rd: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
      },
    },
    {
      id: 'c16',
      n: 'HGX B300, 16 nodes',
      r: 128,
      d: {
        ar: {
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
            'Tree/LL128',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'NVLSTree/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        ag: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rs: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        bc: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rd: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
      },
    },
    {
      id: 'n1',
      n: 'GB200 NVL72, 1 rack',
      r: 72,
      d: {
        ar: {
          w: [
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
            'NVLS/Simple',
          ],
        },
        arS: {
          w: [
            'AGxLLMC_R',
            'AGxLLMC_R',
            'AGxLLMC_R',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
            'RSxLDMC_AGxSTMC',
          ],
        },
        ag: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        agS: {
          w: [
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
            'STMC',
          ],
        },
        rs: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rsS: {
          w: [
            'LL',
            'LL',
            'LL',
            'LL',
            'LL',
            'LL',
            'LL',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
            'LDMC',
          ],
        },
        bc: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rd: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
      },
    },
    {
      id: 'b1g',
      n: 'B200, 16 nodes, 1 GPU each',
      r: 16,
      d: {
        ar: {
          w: [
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
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        ag: {
          w: [
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rs: {
          w: [
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'PAT/Simple',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        bc: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
        rd: {
          w: [
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/LL128',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
            'Ring/Simple',
          ],
        },
      },
    },
  ];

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
      ],
      row = [
        [28, 170],
        [252, 170],
        [476, 170],
        [700, 170],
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
    var hub = { x: 28, y: 28, w: 804, h: 42, t: 'NVSwitch' },
      hp = function (d) {
        return [row[d][0] + 66, 49];
      };
    var all = function (R) {
        return function () {
          return (1 << R) - 1;
        };
      },
      own = function (r) {
        return 1 << r;
      };
    var S = {};

    S.arNvls = function () {
      var o = Sim({
        id: 'arNvls',
        R: 4,
        B: 4,
        init: own,
        goal: all(4),
        pos: row,
        hubs: [hub],
        H: 262,
        vl: 1,
      });
      o.step(
        'Each GPU reads its block through the switch. The switch reads all four copies, adds them, and returns one result.',
        function (A) {
          each(4, function (b) {
            A.gather([0, 1, 2, 3], b, hp(b), b);
          });
        },
      );
      o.step(
        'Each GPU writes its complete block one time. The switch makes the copies for all GPUs.',
        function (A) {
          each(4, function (b) {
            A.cast(b, b, hp(b), [0, 1, 2, 3]);
          });
        },
      );
      return o;
    };
    S.arMesh = function () {
      var o = Sim({ id: 'arMesh', R: 4, B: 4, init: own, goal: all(4), pos: ring, links: ml, H: 300 });
      o.step('Each GPU loads its block from the memory of all other GPUs and adds the data.', function (A) {
        each(4, function (d) {
          each(4, function (s) {
            if (s !== d) A.send(s, d, d, 'add');
          });
        });
      });
      o.step('Each GPU stores its complete block to the memory of all other GPUs.', function (A) {
        each(4, function (s) {
          each(4, function (d) {
            if (s !== d) A.send(s, d, s, 'set');
          });
        });
      });
      return o;
    };
    S.arLL = function () {
      var o = Sim({
        id: 'arLL',
        R: 4,
        B: 5,
        heads: ['0', '1', '2', '3', 'sum'],
        init: function (r, b) {
          return r === b ? 1 << r : 0;
        },
        goal: function (r, b) {
          return b === 4 ? 15 : 1 << b;
        },
        pos: [
          [14, 170],
          [226, 170],
          [438, 170],
          [650, 170],
        ],
        hubs: [{ x: 14, y: 28, w: 832, h: 42, t: 'NVSwitch' }],
        H: 262,
        vl: 1,
      });
      o.step(
        'Each GPU writes its full input one time. The switch copies it into a slot of each GPU.',
        function (A) {
          each(4, function (r) {
            A.cast(r, r, [14 + 212 * r + 80, 49], [0, 1, 2, 3]);
          });
        },
      );
      o.step('Each GPU adds the four slots. No more communication is necessary.', function (A) {
        each(4, function (r) {
          each(4, function (b) {
            A.local(r, b, 4);
          });
        });
      });
      return o;
    };

    S.agMc = function () {
      var o = Sim({
        id: 'agMc',
        ag: 1,
        R: 4,
        B: 4,
        init: function (r, b) {
          return r === b ? 1 << r : 0;
        },
        goal: function (r, b) {
          return 1 << b;
        },
        pos: row,
        hubs: [hub],
        H: 262,
        vl: 1,
      });
      o.step(
        'Each GPU writes its block one time to a multicast address. The switch copies the block to all GPUs.',
        function (A) {
          each(4, function (b) {
            A.cast(b, b, hp(b), [0, 1, 2, 3]);
          });
        },
      );
      return o;
    };
    S.agMesh = function () {
      var o = Sim({
        id: 'agMesh',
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
        links: ml,
        H: 300,
      });
      o.step(
        'Each GPU writes its block to the memory of all other GPUs. All transfers start at the same time.',
        function (A) {
          each(4, function (s) {
            each(4, function (d) {
              if (s !== d) A.send(s, d, s, 'set');
            });
          });
        },
      );
      return o;
    };
    S.rsMc = function () {
      var o = Sim({
        id: 'rsMc',
        R: 4,
        B: 4,
        init: own,
        goal: function (r, b) {
          return r === b ? 15 : 0;
        },
        pos: row,
        hubs: [hub],
        H: 262,
        vl: 1,
      });
      o.step(
        'Each GPU reads its block through the switch. The switch adds the four copies and returns one result.',
        function (A) {
          each(4, function (b) {
            A.gather([0, 1, 2, 3], b, hp(b), b);
          });
        },
      );
      return o;
    };
    S.rsMesh = function () {
      var o = Sim({
        id: 'rsMesh',
        R: 4,
        B: 4,
        init: own,
        goal: function (r, b) {
          return r === b ? 15 : 0;
        },
        pos: ring,
        links: ml,
        H: 300,
      });
      o.step('Each GPU loads its block from all other GPUs and adds the data.', function (A) {
        each(4, function (d) {
          each(4, function (s) {
            if (s !== d) A.send(s, d, d, 'add');
          });
        });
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

    var star = [];
    each(7, function (i) {
      star.push([0, i + 1]);
    });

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

  /* multicast: stores and loads */
  (function () {
    var f = $('mcOps');
    if (!f) return;
    var svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      D = 3600,
      was = -1,
      SY = 78,
      GY = 176,
      o = { R: 4 },
      os = { R: 4, solid: 1 };
    var T = [
      '<b>One store for each GPU</b> GPU 0 sends the same block 3 times.',
      '<b>Multicast store</b> GPU 0 sends the block one time. The switch makes the copies.',
      '<b>One load for each GPU</b> GPU 0 reads 3 blocks and adds them.',
      '<b>Multicast load</b> The switch reads all GPUs and adds the data. GPU 0 gets one block.',
    ];
    function gx(r) {
      return 14 + r * 119;
    }
    function inn(r) {
      return [gx(r) + 31, GY + 49];
    }
    function out(r) {
      return [gx(r) + 75, GY + 49];
    }
    function tok(p, k, q) {
      return (
        '<g class="tok" transform="translate(' +
        (p[0] - 14).toFixed(1) +
        ',' +
        (p[1] - 14).toFixed(1) +
        ')">' +
        cellArt(0, 0, 28, k, q, 0) +
        '</g>'
      );
    }
    player(
      f,
      D * 4,
      function (t) {
        var p = Math.floor(t / D) % 4,
          u = (t - p * D) / (D - 1000),
          k = [0, 0, 0, 0],
          n = 0,
          tk = '',
          r,
          v,
          q = p < 2 ? os : o,
          a,
          z;
        if (p !== was) {
          was = p;
          cap.innerHTML = T[p];
        }
        if (p === 0)
          for (r = 1; r < 4; r++) {
            v = (u - (r - 1) * 0.22) / 0.5;
            if (v > 0) n++;
            if (v >= 1) k[r] = 1;
            else if (v > 0) tk += tok(along([inn(0), [inn(0)[0], SY], [out(r)[0], SY], out(r)], v), 1, q);
          }
        if (p === 1) {
          if (u > 0) n = 1;
          if (u < 0.45) tk = tok(along([inn(0), [inn(0)[0], SY]], Math.max(0, u / 0.45)), 1, q);
          else
            for (r = 0; r < 4; r++) {
              v = (u - 0.45) / 0.5;
              if (v >= 1) k[r] = 1;
              else tk += tok(along([[inn(0)[0], SY], [out(r)[0], SY], out(r)], v), 1, q);
            }
        }
        if (p === 2) {
          k[0] = 1;
          for (r = 1; r < 4; r++) {
            v = (u - (r - 1) * 0.22) / 0.5;
            if (v >= 1) {
              k[0] |= 1 << r;
              n++;
            } else if (v > 0)
              tk += tok(along([inn(r), [inn(r)[0], SY], [out(0)[0], SY], out(0)], v), 1 << r, q);
          }
        }
        if (p === 3) {
          if (u < 0.5)
            for (r = 0; r < 4; r++)
              tk += tok(along([inn(r), [inn(r)[0], SY], [out(0)[0], SY]], Math.max(0, u / 0.5)), 1 << r, q);
          else {
            v = (u - 0.5) / 0.45;
            if (v >= 1) {
              k[0] = 15;
              n = 1;
            } else tk = tok(along([[out(0)[0], SY], out(0)], v), 15, q);
          }
        }
        var h =
          '<text x="14" y="26" class="tb">' +
          (p < 2 ? 'Blocks that GPU 0 sends: ' : 'Blocks that GPU 0 receives: ') +
          n +
          '</text><text x="476" y="26" text-anchor="end" class="ti">' +
          ['multicast: no', 'multicast: yes', 'multicast: no', 'multicast: yes'][p] +
          '</text><rect x="14" y="' +
          (SY - 20) +
          '" width="462" height="40" rx="6" class="cl"/><text x="245" y="' +
          (SY + 4) +
          '" text-anchor="middle" class="ti">' +
          (p === 1 ? 'NVSwitch copies' : p === 3 ? 'NVSwitch adds' : 'NVSwitch') +
          '</text>';
        for (r = 0; r < 4; r++) {
          h +=
            '<line x1="' +
            (gx(r) + 53) +
            '" y1="' +
            (SY + 20) +
            '" x2="' +
            (gx(r) + 53) +
            '" y2="' +
            GY +
            '" class="lk"/><rect x="' +
            gx(r) +
            '" y="' +
            GY +
            '" width="105" height="74" rx="6" class="gpu"/><text x="' +
            (gx(r) + 53) +
            '" y="' +
            (GY + 15) +
            '" text-anchor="middle" class="tb">GPU ' +
            r +
            '</text><text x="' +
            inn(r)[0] +
            '" y="' +
            (GY + 31) +
            '" text-anchor="middle" class="bh">in</text><text x="' +
            out(r)[0] +
            '" y="' +
            (GY + 31) +
            '" text-anchor="middle" class="bh">out</text>';
          a = inn(r);
          z = out(r);
          h +=
            cellArt(a[0] - 14, a[1] - 14, 28, p < 2 ? (r ? 0 : 1) : 1 << r, q, 0) +
            cellArt(z[0] - 14, z[1] - 14, 28, k[r], q, 0);
        }
        svg.innerHTML = h + tk;
      },
      D * 2 - 200,
    );
  })();
  /* multicast: where the model selects it */
  (function () {
    var f = $('mcMap');
    if (!f) return;
    var svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      D = MODEL,
      T = 3800,
      was = -1,
      X = 176,
      W = 26.8;
    function use(w) {
      return /^(NVLS|NVLSTree)\/|LDMC_AGxSTMC/.test(w)
        ? 3
        : /LDMC/.test(w)
          ? 2
          : /(LLMC|STMC)/.test(w)
            ? 1
            : 0;
    }
    var C = ['bx2', 'cl', 'hst', 'acc'],
      lb = ['1 KiB', '32 KiB', '1 MiB', '32 MiB', '1 GiB', '16 GiB'],
      li = [0, 5, 10, 15, 20, 24];
    function band(y, a, b, c, t) {
      var w = (b - a) * W - 2,
        s = t.replace('/Simple', ''),
        e = s + ['', ' · copies', ' · adds', ' · adds and copies'][c];
      if (c && e.length * 6.7 < w - 6 && !/:/.test(s)) s = e;
      if (s.length * 6.7 > w - 6) s = s.split('/')[0];
      if (s.length * 6.7 > w - 6) s = '';
      return (
        '<rect x="' +
        (X + a * W + 1) +
        '" y="' +
        y +
        '" width="' +
        w +
        '" height="24" rx="4" class="' +
        C[c] +
        '"/><text x="' +
        (X + ((a + b) / 2) * W) +
        '" y="' +
        (y + 16) +
        '" text-anchor="middle" class="' +
        (c ? 'ti' : 'ts') +
        '">' +
        s +
        '</text>'
      );
    }
    function row(y, n, w) {
      var h = '<text x="14" y="' + (y + 16) + '" class="ti">' + n + '</text>',
        i = 0,
        j;
      while (i < 25) {
        for (j = i; j < 25 && w[j] === w[i]; ) j++;
        h += band(y, i, j, use(w[i]), w[i]);
        i = j;
      }
      return h;
    }
    function all(y, n, c, t) {
      return '<text x="14" y="' + (y + 16) + '" class="ti">' + n + '</text>' + band(y, 0, 25, c, t);
    }
    player(
      f,
      T * D.length,
      function (t) {
        var i = Math.floor(t / T) % D.length;
        if (i === was) return;
        was = i;
        var s = D[i],
          m = s.d,
          h = '',
          y = 30,
          one = /1 GPU each/.test(s.n),
          multi = !m.arS;
        cap.innerHTML =
          '<b>' +
          s.n +
          '</b> ' +
          (one
            ? 'No GPU has a neighbor on NVLink, so multicast is not possible.'
            : multi
              ? 'Multicast works in each node. The network part does not use it.'
              : 'All GPUs are in one NVLink domain.');
        li.forEach(function (k, q) {
          h +=
            '<text x="' +
            (X + k * W + W / 2) +
            '" y="18" text-anchor="middle" class="ts">' +
            lb[q] +
            '</text>';
        });
        h += '<text x="14" y="18" class="tb">General</text>';
        [
          ['AllReduce', 'ar'],
          ['AllGather', 'ag'],
          ['ReduceScatter', 'rs'],
          ['Broadcast', 'bc'],
          ['Reduce', 'rd'],
        ].forEach(function (r) {
          h += row(y, r[0], m[r[1]].w);
          y += 29;
        });
        h += all(y, 'AlltoAll and others', 0, 'Sends and receives');
        y += 50;
        h += '<text x="14" y="' + (y - 7) + '" class="tb">Symmetric windows</text>';
        if (one)
          h +=
            all(y, 'AllGather', 0, 'No multicast kernel') +
            all(y + 29, 'ReduceScatter', 0, 'No multicast kernel') +
            all(y + 58, 'AllReduce', 0, 'General kernels');
        else if (multi)
          h +=
            all(y, 'AllGather', 1, 'RailRing_LsaSTMC') +
            all(y + 29, 'ReduceScatter', 2, 'RailA2A_LsaLDMC or RailA2A_LsaLD: the cost table selects') +
            all(y + 58, 'AllReduce', 0, 'General kernels, see above');
        else
          h +=
            row(y, 'AllReduce', m.arS.w) +
            row(y + 29, 'AllGather', m.agS.w) +
            row(y + 58, 'ReduceScatter', m.rsS.w);
        svg.innerHTML = h;
      },
      10,
    );
  })();
  /* multicast: minimum of the counters */
  (function () {
    var f = $('mcMin');
    if (!f) return;
    var svg = f.querySelector('svg'),
      cap = f.querySelector('.acap'),
      was = '',
      R = [
        [300, 620],
        [900, 500],
        [200, 880],
        [1500, 560],
      ];
    player(
      f,
      9500,
      function (t) {
        var c = R.map(function (a) {
            return Math.max(0, Math.min(8, Math.floor((t - a[0]) / a[1])));
          }),
          m = Math.min.apply(0, c);
        if (c.join() === was) return;
        was = c.join();
        cap.innerHTML =
          '<b>Minimum: ' +
          m +
          '</b> ' +
          (m === 8
            ? 'All GPUs are ready. The head can use all 8 steps.'
            : m
              ? 'The head can use ' +
                (m === 1 ? 'step 0' : 'steps 0 to ' + (m - 1)) +
                '. It waits for GPU ' +
                c.indexOf(m) +
                '.'
              : 'The head waits for GPU ' + c.indexOf(0) + '.');
        var h = '',
          r,
          i;
        for (i = 0; i < 8; i++)
          h += '<text x="' + (84 + i * 33) + '" y="20" text-anchor="middle" class="ts">' + i + '</text>';
        if (m) h += '<rect x="66" y="26" width="' + (m * 33 + 3) + '" height="172" rx="6" class="cl"/>';
        for (r = 0; r < 4; r++) {
          h += '<text x="12" y="' + (52 + r * 42) + '" class="tb">GPU ' + r + '</text>';
          for (i = 0; i < 8; i++)
            h +=
              '<rect x="' +
              (70 + i * 33) +
              '" y="' +
              (34 + r * 42) +
              '" width="28" height="28" rx="4" class="' +
              (i < c[r] ? 'pd' : 'cell') +
              '"/>';
          h +=
            '<line x1="334" x2="366" y1="' +
            (48 + r * 42) +
            '" y2="' +
            (48 + r * 42) +
            '" class="lk"/><text x="350" y="' +
            (43 + r * 42) +
            '" text-anchor="middle" class="ts">' +
            c[r] +
            '</text>';
        }
        h +=
          '<rect x="368" y="26" width="110" height="172" rx="6" class="cl"/><text x="423" y="52" text-anchor="middle" class="tb">NVSwitch</text><text x="423" y="100" text-anchor="middle" class="ti">minimum</text><text x="423" y="136" text-anchor="middle" style="font-size:30px;font-weight:600">' +
          m +
          '</text>';
        svg.innerHTML = h;
      },
      5200,
    );
  })();
  /* link use: one small figure for each algorithm */
  (function () {
    var H = 371,
      B = 722,
      N4 = 48,
      F = {
        lkArNvls: [
          ['Ring, H100, 1 node', H, 1.75, 0, 206],
          ['NVLS, H100, 1 node', H, 1.125, 0, 272],
          ['NVLS, GB200 NVL72', B, 1.014, 0, 465],
        ],
        lkAgNvls: [
          ['Ring, H100, 1 node', H, 0.875, 0, 411],
          ['NVLS, H100, 1 node', H, 1, 0, 208],
          ['NVLS, B200, 1 node', B, 1, 0, 363],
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
      id: 'n9',
      kind: 'mc',
      answer: '1',
      q: 'On one HGX H100 node, NVLS gives a large gain for AllReduce and no gain for AllGather. Why?',
      options: [
        'AllGather cannot use a multicast write',
        'The ring already receives each AllGather byte only one time',
        'The switch is slower when it copies than when it adds',
        'AllGather always uses the copy engines',
      ],
      read: 'Read: part 2, AllGather',
      why: '<p>In a Ring AllReduce, each byte uses the link almost two times, and NVLS removes one of them. In an AllGather, each GPU must receive N − 1 blocks with any algorithm.</p>',
    },
    {
      id: 'n10',
      kind: 'mc',
      answer: '2',
      q: 'All buffers are in symmetric windows. The communicator has two HGX B200 nodes. Which kernel does AllReduce use for 64 MiB?',
      options: ['RSxLDMC_AGxSTMC', 'RailRing_LsaSTMC', 'A general kernel, NVLSTree', 'AGxLLMC_R'],
      read: 'Read: part 2, AllReduce',
      why: '<p>The symmetric AllReduce kernels need all ranks in one NVLink domain. There is no valid symmetric kernel, so the general table makes the decision.</p>',
    },
    {
      id: 'n11',
      kind: 'mc',
      answer: '0',
      q: 'You want AllReduce to use fewer CTAs on one B200 node, with the same speed or better for 64 MiB. What do you try first?',
      options: [
        'Register the buffers as symmetric windows',
        'Set NCCL_PROTO=LL',
        'Set NCCL_ALGO=ring',
        'Set NCCL_THREAD_THRESHOLDS to a small value',
      ],
      read: 'Read: <a href="#symcost">Cost model for symmetric kernels</a>',
      why: '<p>The symmetric multicast kernel uses 4 CTAs, and the general NVLS kernel uses up to 24. The symmetric model also has a price for each CTA.</p>',
    },
    {
      id: 'n21',
      kind: 'mc',
      answer: '2',
      q: 'An AllReduce uses FP32 data and the operation <code>ncclMax</code>, on one HGX H100 node with normal buffers. The message has 64 MiB. Can NCCL use NVLS?',
      options: [
        'Yes, because the message is large',
        'Yes, but only with registered buffers',
        'No, because the switch cannot calculate the maximum of FP32 data',
        'No, because NVLS supports only AllGather',
      ],
      read: 'Read: <a href="#ar-nvls">AllReduce, NVLS</a>',
      why: '<p>For FP32 and FP64, the switch supports only the sum. NCCL then selects the best ring or tree.</p>',
    },
    {
      id: 'n22',
      kind: 'num',
      answer: '8',
      q: 'An AllGather runs on 8 GPUs in one NVLink domain. Each GPU supplies 1 MiB and uses one multicast store. How many MiB does each GPU receive through its links?',
      tol: 0.0,
      unit: 'MiB',
      read: 'Read: <a href="#ag-nvls">AllGather, NVLS</a>',
      why: '<p>The switch also sends the block of a GPU back to that GPU. Thus each GPU receives 8 blocks, one more than with a ring.</p>',
    },
  ];
  (function () {
    const KEY = 'nccl-internals-3-inside-the-node-nvlink-nvswitch:puzzles';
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
