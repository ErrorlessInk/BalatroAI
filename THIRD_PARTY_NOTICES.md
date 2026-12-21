# Third-party sources

## Jackdaw

Engine source: https://github.com/TylerFlar/jackdaw-balatro

Tested version: v0.3.2, commit `0d81301187756917ea4a140a9ccf2531b2974480`.

The engine is installed separately under `vendor/jackdaw` by bootstrap scripts, retaining its original LICENSE and notices. Native build dependencies use the pinned original engine. We do not claim to have authored its game rules or validation corpus. Balatro is created by LocalThunk and published by Playstack; this repository includes no original game executable, art, audio or game license.

Jackdaw MIT notice:

Copyright (c) 2026 Tyler Flar

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## AlphaDefect

Research and architecture reference: https://github.com/hmty-CHEN/AlphaDefect-Public

Inspected revision: `800db3039162647bf0ad13ed379f155cc5806f5f`.

Paper: Chen, Yu, Komiyama and Huang, *AlphaDefect: Expert-Level AI for Slay the Spire 2*, arXiv:2611.31076v1, https://arxiv.org/html/2611.31076v1 .

BalatroAI's policy/PPO/search implementation is new code. No AlphaDefect game assets, weights or third-party catalogs are included. We acknowledge its ideas of entity-based observations, semantic action candidates, engine-computed public consequences, whole-run PPO and sampled-world search. Its MIT code license does not replace third-party terms described in its NOTICE.md.

## AnteZero (effect table)

`balatro_ai/effects_table.py` takes the layout and the rows of its table (what each joker, consumable, voucher and booster pack does) from AnteZero, file `agent/src/antezero_agent/effects.py`, source https://github.com/namecallfilter/antezero (read from the mirror https://github.com/ksprague1/antezero). Changes are listed at the top of that file.

AnteZero MIT notice:

MIT License

Copyright (c) 2026 namecallfilter (https://github.com/namecallfilter/antezero)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

