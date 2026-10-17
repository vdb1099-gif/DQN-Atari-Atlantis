# Third-party notices

The DQN implementation was developed by Vincenzo Di Benedetto. Standard Atari
wrappers were adapted by the author from CleanRL's `cleanrl_utils.atari_wrappers`.
The exact upstream revision is unspecified. Applicable CleanRL, Stable-Baselines3
and OpenAI Baselines notices are retained below. The custom RewardScalingWrapper
was developed by Vincenzo Di Benedetto for Atlantis. Scaling is a design choice,
not a demonstrated improvement over clipping. These software notices do not
license Atari ROMs or game audiovisual content.

## CleanRL

Source: [official Atari wrappers](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl_utils/atari_wrappers.py).
License: [official aggregated LICENSE](https://github.com/vwxyzjn/cleanrl/blob/master/LICENSE).
The general CleanRL MIT notice below applies here; unrelated file-specific
Procgen, SAC, TD3, CONTRIBUTING and Isaac Gym sections are not attributed to these
Atari wrappers.

MIT License

Copyright (c) 2019 CleanRL developers

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Stable-Baselines3 notice inherited through CleanRL

The copyright holders and year range below are taken from CleanRL's Atari wrapper
file header. That header identifies MIT licensing and includes the permission
notice. The complete MIT terms, including warranty disclaimer, are retained here.

MIT License

Copyright (c) 2019-2023 Antonin Raffin, Ashley Hill, Anssi Kanervisto,
Maximilian Ernestus, Rinu Boney, Pavan Goli, and other contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Stable-Baselines3

Source: [Atari wrappers](https://raw.githubusercontent.com/DLR-RM/stable-baselines3/master/stable_baselines3/common/atari_wrappers.py).
License: [upstream MIT notice](https://github.com/DLR-RM/stable-baselines3/blob/master/LICENSE).
These mutable upstream references were inspected on 2026-10-11; they are comparison
sources, not claims about the project's exact upstream revision.

The MIT License

Copyright (c) 2019 Antonin Raffin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

## OpenAI Baselines

Source: [Atari wrappers](https://github.com/openai/baselines/blob/master/baselines/common/atari_wrappers.py).
License: [upstream MIT notice](https://github.com/openai/baselines/blob/master/LICENSE).
The notice is retained conservatively for inherited Baselines-family portions.
The owner copied from CleanRL, not directly from Baselines. Specific Baselines
portions in the owner's historical CleanRL revision have not been authenticated. The exact historical revision remains unverified.

The MIT License

Copyright (c) 2017 OpenAI (http://openai.com)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
