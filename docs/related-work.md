# 関連研究

調査経緯：2026年11月28日、Gemini Deep Research による6領域の先行研究調査を実施。
本ドキュメントの「検証済み」は、著者側で一次ソース（出版社ページ・arXiv・dblp）に
当たって書誌情報を確認したものを指す。「要再確認」は調査報告に記載があるが
一次確認が済んでいないもので、論文執筆時に必ず確認する。

## 最も近い先行研究（検証済み）

| 研究 | 書誌 | 空間・操作 | 本研究との差異 |
|---|---|---|---|
| IELDM — Interactive Latent Diffusion Model | Videau, Knizev, Leite, Schoenauer, Teytaud. GECCO 2023, pp. 586–596. DOI: 10.1145/3583131.3590471 | LDM の潜在変数とテキスト埋め込み。Voronoi 交配、局所突然変異、2プロンプト間線形補間 | 人間の対話的選抜＋サロゲートモデルによる目的探索が前提。多世代の多様性崩壊・遺伝子移入は対象外 |
| Diffusion Crossover | Kumada, Hiwa, Hiroyasu. arXiv:2604.14790 (2026) | DDPM の逆拡散ノイズ系列に対する球面線形補間（Slerp）を「交配」と定義 | ゲノムは条件付けではなくノイズ系列。人間の対話的選抜（IEC）が前提で、多世代の集団動態は対象外 |
| QD-Diffusion — Uncovering the Generative Landscape of Diffusion Models | Janmohamed, Correia, Machado, Cully. arXiv:2610.15724 | 拡散モデルの潜在ノイズ＋条件付け埋め込みを QD 最適化。h-space スペクトル突然変異、Dominated Novelty Search | 適応度（FID 等）とアーカイブを伴う最適化が前提。交配による崩壊・創始者効果の検証なし |
| Inference-Time Optimization of Prompt Embeddings | Neto, Correia, Machado. arXiv:2511.03913 (2025) | SDXL-Turbo のプロンプト埋め込みを sep-CMA-ES で最適化 | 審美スコア＋CLIPScore の単一目的最適化。多様性維持や集団遺伝学は対象外 |

## 系譜となる研究（検証済み）

PDF を入手しタイトルページで照合済みのもの。ファイルは `references/pdf/` を参照。

| 研究 | 書誌 | 関係 |
|---|---|---|
| Picbreeder | Secretan et al. Evolutionary Computation 19(3): 373–403, 2011. DOI: 10.1162/EVCO_a_00030 | CPPN を遺伝子型とする協調型 IEC。画像交配進化の直系の先祖 |
| Novelty Search | Lehman & Stanley. "Abandoning Objectives: Evolution Through the Search for Novelty Alone." Evolutionary Computation 19(2): 189–223, 2011. DOI: 10.1162/EVCO_a_00025 | 本研究の新奇性選抜の理論的基盤。アーカイブ付きが原典であり、本研究の「アーカイブなし」条件との対比が H5 になる |
| Artificial Evolution for Computer Graphics | Sims. SIGGRAPH '91 / Computer Graphics 25(4): 319–328. DOI: 10.1145/122718.122752 | IEC の起源 |
| Deep Interactive Evolution | Bontrager et al. EvoMUSART 2018. arXiv:1801.08230 | GAN 潜在空間をゲノムとする DeepIE |
| MAP-Elites | Mouret & Clune. "Illuminating search spaces by mapping elites." arXiv:1504.04909 | Quality-Diversity の基礎 |
| The Vendi Score | Friedman & Dieng. arXiv:2210.02410 | 参照データ不要の多様性指標。本研究の指標設計に採用予定 |
| Model Collapse | Alemohammad et al. "Self-Consuming Generative Models Go MAD." arXiv:2307.01850 / Shumailov et al. "The Curse of Recursion." arXiv:2305.17493（Nature 2024 版が発展形） | モデル崩壊。本研究はその推論時・条件付け空間版のアナロジーを検証する |
| ImageBreeder | Sobania, Briesch & Rothlauf. GECCO 2025, pp. 463–471. DOI: 10.1145/3712256.3726439 | 拡散モデルの潜在空間交配を含む10種の変異演算子を ImageReward 目的関数で比較。QD-Diffusion でもベースライン演算子として採用。目的関数あり・多世代の集団動態は対象外 |

## 系譜となる研究（要再確認：調査報告より）

- Eiben et al. (1994) 多親交配（multi-parent recombination）、UNDX (Ono & Kobayashi, 1997)、SPX (Tsutsui et al., 1999) — 実数値多親交叉と分散保存の理論。三元交雑の位置づけに用いる。
- Cantú-Paz (1998) 並列 GA サーベイ / Whitley et al. (1999) 島モデル — 移住（migration）による多様性維持の古典的知見。
- Ichinose & Arita (2008) — 移住と創始者効果の計算機シミュレーション（多水準選抜の文脈）。

## 未確認（調査報告でも未確認扱い、または著者未検証）

- Inch et al. (2025) "Evolve to Inspire / WANDER"（NeurIPS Workshop とされる）— 著者未検証。

## 本研究の新規性（現時点の評価）

1. 拡散モデルの連続テキスト条件付け空間における「無目的・多世代」人工生命実験の構築。
2. モデル崩壊アナロジー（凸包収縮×遺伝的浮動）の、重みを更新しない推論時ループでの実証。
3. 三元交雑（外部プールからの連続的遺伝子移入）という生成モデル向け多親交配設計。
4. アーカイブなし新奇性選抜下での「新奇性駆動型の創始者効果」の観測。
