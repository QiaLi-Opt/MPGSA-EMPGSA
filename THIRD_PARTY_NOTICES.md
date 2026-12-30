# Third-party notices

The root [MIT License](LICENSE) covers the original MPGSA and EMPGSA code. The components below are distributed under their respective license terms.

## Component inventory

| Component and local paths | Attribution | License and local notice |
| --- | --- | --- |
| ManPG adaptations: `SSN_subproblem/Semi_newton_matrix.m`, `SSN_subproblem/conjgrad.m`, `misc/proximal_l1.m` | ManPG; upstream documentation by Shixiang Chen; accompanying paper by Shixiang Chen, Shiqian Ma, Anthony Man-Cho So, and Tong Zhang | MIT as stated in the upstream README; see the provenance record below |
| ALMSN adaptation in `algorithm/normal/ALMSN.m` | Upstream ALMSSN implementation accompanying the paper by Yuhao Zhou, Chenglong Bao, Chao Ding, and Jun Zhu | GNU GPL version 3, [license text](licenses/ALMSN_LICENSE.txt) |
| `misc/DuplicationM.m`, `misc/itril.m` | Bruno Luong, 2009 | BSD-2-Clause; [original license text](licenses/BrunoLuong_LICENSE.txt) |
| `misc/kpNorm.m` | Nathaniel Johnston, QETLAB | BSD-2-Clause; [original license text](licenses/QETLAB_LICENSE.txt) |
| `toolbox/OptM/` | Zaiwen Wen and Wotao Yin; bundled notices specify 2010 and 2018 | GPL-3.0-or-later; [LICENSE](toolbox/OptM/LICENSE) and [package README](toolbox/OptM/readme.md) |
| `toolbox/manopt/` | Nicolas Boumal and the contributors named in the bundled source | GPL-3.0-or-later; [LICENSE.txt](toolbox/manopt/LICENSE.txt), [COPYING.txt](toolbox/manopt/COPYING.txt), and component-specific notices |
| `libsvm-3.33/`, including its source, binaries, MEX files, and JAR | Chih-Chung Chang and Chih-Jen Lin; bundled notice specifies 2000-2023 | BSD-3-Clause; [COPYRIGHT](libsvm-3.33/COPYRIGHT) |

Original source headers and the bundled license files are retained. The upstream ManPG package itself contains some of the separately attributed utilities above; their file-specific attribution and original licenses remain applicable.

## ManPG attribution and adaptations

Upstream repository: <https://github.com/chenshixiang/ManPG>.

The [upstream README](https://github.com/chenshixiang/ManPG/blob/fa6f645b9492d106b3ad7a895651a786c27c973e/README.md) identifies MIT as the license and credits Shixiang Chen at the Chinese University of Hong Kong in 2019.

The upstream SSN solver and its conjugate-gradient and proximal helpers are in `manpg_code_share/SSN_subproblem/` and `manpg_code_share/misc/`.

For academic use of the ManPG component, please cite:

> Shixiang Chen, Shiqian Ma, Anthony Man-Cho So, and Tong Zhang. *Proximal Gradient Method for Nonsmooth Optimization over the Stiefel Manifold*. arXiv:1811.00980.

## ALMSN adaptation

The ALMSN solver used for comparison is adapted from the [upstream sparse PCA solver](https://github.com/miskcoo/almssn/blob/8ac940f394b421e29b5d5964a39d01b07892b51d/almssn/SPCANewtonNew.m). The adaptation uses the sparse trace-ratio objective and its derivatives, with changes to the line searches and convergence checks.

The adapted solver is distributed under the GNU GPL version 3. The [local license text](licenses/ALMSN_LICENSE.txt) reproduces the [upstream license](https://github.com/miskcoo/almssn/blob/8ac940f394b421e29b5d5964a39d01b07892b51d/LICENSE).

The accompanying paper is Yuhao Zhou, Chenglong Bao, Chao Ding, and Jun Zhu, *A semismooth Newton based augmented Lagrangian method for nonsmooth optimization on matrix manifolds*, Mathematical Programming, 201, 1–61 (2023). See the [published article](https://doi.org/10.1007/s10107-022-01898-1).

## Bruno Luong's triangular-indexing utilities

The local `DuplicationM.m` and `itril.m` headers identify Bruno Luong and March 21, 2009. The original package is [Triangular and diagonal indexing](https://www.mathworks.com/matlabcentral/fileexchange/23391-triangular-and-diagonal-indexing), version 1.0.0.

The original BSD license, including its 2009 copyright notice, is reproduced without alteration in [licenses/BrunoLuong_LICENSE.txt](licenses/BrunoLuong_LICENSE.txt). Its source is the license link served by the original package:

<https://addons.mathworks.com/downloads/e5/e56211ba-4a80-11e4-9553-005056977bd0/1.0.0/license.txt>.

The project provides an independent implementation in `misc/itriu.m`.

## QETLAB utility

Upstream repository: <https://github.com/nathanieljohnston/QETLAB>.

The bundled `misc/kpNorm.m` carries the Nathaniel Johnston/QETLAB copyright notice dated June 24, 2015.

The upstream BSD-2-Clause license, including its 2014 copyright notice, is reproduced without alteration in [licenses/QETLAB_LICENSE.txt](licenses/QETLAB_LICENSE.txt):

<https://github.com/nathanieljohnston/QETLAB/blob/d8589610f00cff106537268dee2e2a1153f3a601/license.txt>.

## Bundled package notices

The license statements above describe the copies included in this repository. Other releases of those projects may have different terms.

The bundled Manopt copy includes additional component notices, including `multiprodmultitransp_license.txt` and `license for original GenRTR code.txt`. Its own `LICENSE.txt`, `CREDITS.txt`, and file headers identify the relevant third-party components. Those notices remain part of the distribution.
