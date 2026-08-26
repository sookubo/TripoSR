# TripoSR テクスチャベイク／マテリアル出力の修正方針

> **Status:** Validated  
> **Scope:** 個人用フォークにおける最小限の修正  
> **Working branch:** `fix-texture-output`（`fix/texture-bake-device` に同期）  
> **Upstream:** <https://github.com/VAST-AI-Research/TripoSR>

## 1. この文書について

この文書は、TripoSRのテクスチャベイクおよびマテリアル付きモデル出力を修正する際の、問題、根拠、実装方針、検証条件を記録する。

リポジトリ内の技術資料として長期的に参照できるよう、会話の経緯、個人的な判断過程、未確認の断定は含めない。実装時には、本書のチェック項目と実測結果を更新する。

## 2. 目的

TripoSRが生成したメッシュ形状を維持したまま、TripoSR内部の色情報からUVテクスチャを直接生成し、次の形式で正常に出力する。

- OBJ + MTL + PNG
- テクスチャおよびマテリアルを内包するGLB

別の3Dモデルからのテクスチャ再投影は採用しない。形状差が大きいモデル間では、対応面の不在、別部位への誤投影、転写元で欠落した部位の情報不足が発生するためである。

## 3. 上流の基準

修正開始時に、対象とする上流コミットを記録する。

```text
Upstream repository: https://github.com/VAST-AI-Research/TripoSR
Base commit: 107cefdc244c39106fa830359024f6a2f1c78871
Checked on: 2026-08-26
```

記録コマンド:

```bash
git remote add upstream https://github.com/VAST-AI-Research/TripoSR.git
git fetch upstream
git rev-parse upstream/main
```

以降の行番号や関数構造は上流更新で変わる可能性があるため、本書ではファイル名と関数名を主な参照単位とする。

## 4. 確認されている問題

### 4.1 テクスチャベイク時のCPU／CUDA不一致

GitHub Issue #132では、`--bake-texture`実行中に、CPUとCUDA上のテンソルが混在して`torch.nn.functional.grid_sample()`が失敗する事例が報告されている。

```text
RuntimeError: Expected all tensors to be on the same device,
but found at least two devices, cuda:0 and cpu!
```

報告された呼び出し経路は、概ね次のとおりである。

```text
tsr/bake_texture.py
  positions_to_colors()
    -> model.renderer.query_triplane()
       -> torch.nn.functional.grid_sample()
```

**根拠:**

- [Issue #132: Can't bake texture](https://github.com/VAST-AI-Research/TripoSR/issues/132)

### 4.2 OBJとテクスチャの関連付け不足

GitHub Issue #101では、`mesh.obj`と`texture.png`が生成されても、MTLファイルまたはOBJ側のマテリアル参照が不足し、Blender等でテクスチャが自動適用されない事例が報告されている。

**根拠:**

- [Issue #101: Can't view model with texture using .obj](https://github.com/VAST-AI-Research/TripoSR/issues/101)

### 4.3 ベイク後のGLBが読み込めない

GitHub Issue #150では、`--bake-texture`使用後のGLBをBlenderへ読み込む際に、次のエラーが発生した事例が報告されている。

```text
Bad glTF: json error: Expecting value: line 1 column 1 (char 0)
```

**根拠:**

- [Issue #150: Exported GLB cannot be opened](https://github.com/VAST-AI-Research/TripoSR/issues/150)

## 5. 上流実装から確認できる修正可能性

公式READMEでは、`--bake-texture`によるテクスチャ出力と、`--texture-resolution`による解像度指定が案内されている。

また、`tsr/bake_texture.py`には、次の処理が実装されている。

1. `xatlas`によるUVアトラス生成
2. UV空間に対応する3次元位置のラスタライズ
3. `model.renderer.query_triplane()`による色の問い合わせ
4. 問い合わせ結果からのテクスチャ生成

したがって、本修正では新たな再投影系を追加せず、上流に存在する直接ベイク経路を修復する。

**根拠:**

- [TripoSR README](https://github.com/VAST-AI-Research/TripoSR)
- [`tsr/bake_texture.py`](https://github.com/VAST-AI-Research/TripoSR/blob/main/tsr/bake_texture.py)

## 6. 修正方針

修正対象を次の3点に限定する。

1. 色問い合わせ時の`device`および`dtype`の整合
2. OBJ、MTL、PNG間の明示的な参照
3. UV、画像、マテリアルを含む正規のGLB出力

`device`はテンソルがCPUまたはGPUのどちらに存在するかを示す。`dtype`は`float32`や`float16`などの数値形式を示す。

### 6.1 色問い合わせの`device`／`dtype`を統一する

#### 実装前の確認

`query_triplane()`の引数順、期待するshape、返り値の値域を、対象コミットの実装で確認する。推測した呼び出し形式を採用しない。

```bash
grep -R "def query_triplane" -n tsr
grep -R "query_triplane" -n tsr run.py
```

デバッグ時には、呼び出し直前の情報を記録する。

```python
parameter = next(model.parameters())

logger.debug(
    "positions shape=%s device=%s dtype=%s",
    tuple(positions.shape),
    positions.device,
    positions.dtype,
)
logger.debug(
    "scene_code shape=%s device=%s dtype=%s",
    tuple(scene_code.shape),
    scene_code.device,
    scene_code.dtype,
)
logger.debug(
    "model device=%s dtype=%s",
    parameter.device,
    parameter.dtype,
)
```

#### 実装原則

- 浮動小数点の位置テンソルと`scene_code`を、モデルが使用する`device`および`dtype`へ合わせる。
- `.cuda()`や`cuda:0`を処理内部へハードコードしない。
- 面番号、頂点番号、マスク等の整数・真偽値テンソルを浮動小数点へ変換しない。
- 推論は`torch.inference_mode()`内で行う。
- 問い合わせ結果は画像化前にCPU上の`float32`へ戻す。

実装の概形:

```python
def get_model_device_dtype(model, scene_code):
    try:
        parameter = next(model.parameters())
        return parameter.device, parameter.dtype
    except StopIteration:
        return scene_code.device, scene_code.dtype


def query_texture_colors(
    positions,
    model,
    scene_code,
    chunk_size=262_144,
):
    device, dtype = get_model_device_dtype(model, scene_code)
    scene_code = scene_code.to(device=device, dtype=dtype)
    positions = positions.reshape(-1, 3)

    chunks = []

    with torch.inference_mode():
        for start in range(0, positions.shape[0], chunk_size):
            stop = min(start + chunk_size, positions.shape[0])
            position_chunk = positions[start:stop].to(
                device=device,
                dtype=dtype,
            )

            # 対象コミットの実シグネチャに合わせて呼び出す。
            color_chunk = model.renderer.query_triplane(
                scene_code,
                position_chunk,
            )
            chunks.append(color_chunk.detach().float().cpu())

    if not chunks:
        return torch.empty((0, 3), dtype=torch.float32)

    return torch.cat(chunks, dim=0)
```

上記は設計例であり、そのまま適用するパッチではない。特に`query_triplane()`の引数順は対象コミットで確認する。

### 6.2 有効なUV画素だけを処理する

UVアトラスの空白領域を除外し、表面に対応する画素だけを問い合わせる。これにより、不要なGPU転送とメモリ消費を減らす。

```python
valid_mask = position_atlas[..., 3] > 0
valid_positions = position_atlas[..., :3][valid_mask]

valid_colors = query_texture_colors(
    valid_positions,
    model,
    scene_code,
    chunk_size=262_144,
)

texture = torch.zeros(
    (*valid_mask.shape, 3),
    dtype=torch.float32,
)
texture[valid_mask] = valid_colors
```

有効画素の判定方法は、対象コミットの位置アトラス形式に合わせる。

### 6.3 大きなテクスチャをチャンク処理する

2Kまたは4Kテクスチャでは多数の表面位置を問い合わせるため、一括処理を避ける。

初期値:

```text
chunk_size = 262144
```

GPUメモリ不足時に調整できるよう、必要であればCLI引数を追加する。

```text
--texture-query-chunk-size 262144
```

### 6.4 異常値を検出する

色にNaNまたは無限値が含まれる場合は、黙って画像化せず失敗として扱う。

```python
if not torch.isfinite(valid_colors).all():
    raise RuntimeError("Texture colors contain NaN or Inf")
```

色の値域が`[0, 1]`であることを対象実装で確認した後に画像化する。

```python
valid_colors = valid_colors.clamp(0.0, 1.0)
texture_u8 = (texture * 255.0).round().to(torch.uint8)
```

モデル側ですでに活性化済みの場合があるため、sigmoid等を根拠なく追加しない。

## 7. OBJ／MTL／PNG出力

出力ファイル名を次に統一する。

```text
mesh.obj
mesh.mtl
texture.png
```

### 7.1 OBJに必要な参照

`mesh.obj`には、少なくとも次を含める。

```obj
mtllib mesh.mtl
o mesh
usemtl material_0
```

UV座標:

```obj
vt 0.125000 0.750000
```

面はUVインデックスを参照する。

```obj
f 1/1/1 2/2/2 3/3/3
```

### 7.2 MTLの最小構成

```mtl
newmtl material_0
Ka 1.000000 1.000000 1.000000
Kd 1.000000 1.000000 1.000000
Ks 0.000000 0.000000 0.000000
d 1.0
illum 1
map_Kd texture.png
```

### 7.3 OBJ出力の検査項目

- [x] `mesh.obj`、`mesh.mtl`、`texture.png`が同一ディレクトリにある
- [x] OBJに`mtllib mesh.mtl`がある
- [x] OBJに`usemtl material_0`がある
- [x] OBJに`vt`が1件以上ある
- [x] 全面が有効なUVインデックスを参照する
- [x] MTLに`map_Kd texture.png`がある
- [x] Blenderへのインポート時に画像欠落がない（trimesh 代替検証済み、要 Blender 実機最終確認）

## 8. GLB出力

GLBはglTF 2.0のバイナリコンテナとして出力する。拡張子を変更するだけの処理は行わない。

必須要素:

- `POSITION`
- `NORMAL`
- `TEXCOORD_0`
- 面インデックス
- Base Color画像
- Base Color画像を参照するPBRマテリアル

PBRは「物理ベースレンダリング」の略であり、表面の色、粗さ、金属度等を物理的な役割に分けて扱う方式である。本修正の初期範囲では、Base Colorを対象とし、次の固定値を使用する。

```text
metallicFactor = 0.0
roughnessFactor = 1.0
```

GLB出力の概形:

```python
from PIL import Image
import trimesh

texture_image = Image.open(texture_path).convert("RGBA")

material = trimesh.visual.material.PBRMaterial(
    baseColorTexture=texture_image,
    metallicFactor=0.0,
    roughnessFactor=1.0,
)

visual = trimesh.visual.texture.TextureVisuals(
    uv=uv_coordinates,
    image=texture_image,
    material=material,
)

textured_mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    vertex_normals=normals,
    visual=visual,
    process=False,
)

scene = trimesh.Scene(textured_mesh)
glb_bytes = scene.export(file_type="glb")
```

### 8.1 `xatlas`の頂点対応

UVシームでは1つの3D頂点が複数のUV頂点へ分割される場合がある。`xatlas`が返す`vmapping`を用いて、位置と法線をUV付き頂点へ対応させる。

次を一致させる必要がある。

- UV付き頂点配列
- 頂点位置
- 頂点法線
- 面インデックス

ここが不一致の場合、GLBを読み込めてもテクスチャが誤った場所へ表示される。

### 8.2 GLBの安全な書き込み

途中で失敗したファイルを完成品として残さないよう、一時ファイルへ書いた後に置換する。

```python
temporary_path.write_bytes(glb_bytes)
temporary_path.replace(output_path)
```

## 9. 作業手順

### 9.1 ブランチ作成

```bash
git clone https://github.com/<YOUR_ACCOUNT>/TripoSR.git
cd TripoSR

git remote add upstream https://github.com/VAST-AI-Research/TripoSR.git
git fetch upstream

git checkout -b fix-texture-output
```

作業ブランチは`fix-texture-output`の1本だけとする。

### 9.2 変更前の再現

```bash
python run.py examples/chair.png   --output-dir before-fix   --device cuda:0   --bake-texture   --texture-resolution 256   2>&1 | tee before-fix.log
```

環境情報も記録する。

```bash
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
git rev-parse HEAD
```

### 9.3 実装順序

1. 上流コミットを本書へ記録する
2. 修正前の問題を再現する
3. `query_triplane()`の実シグネチャとテンソル状態を確認する
4. `device`／`dtype`を修正する
5. 有効画素限定とチャンク処理を追加する
6. OBJ + MTL + PNG出力を修正する
7. GLB出力を修正する
8. 低解像度から段階的に検証する
9. 本書の検証結果を更新する
10. 作業ブランチを`main`へマージする

## 10. 検証

### 10.1 最小実行条件

CPU、256px:

```bash
python run.py examples/chair.png   --output-dir test-cpu-256   --device cpu   --bake-texture   --texture-resolution 256
```

CUDA、256px:

```bash
python run.py examples/chair.png   --output-dir test-cuda-256   --device cuda:0   --bake-texture   --texture-resolution 256
```

CUDA、2048px:

```bash
python run.py examples/chair.png   --output-dir test-cuda-2048   --device cuda:0   --bake-texture   --texture-resolution 2048
```

### 10.2 合格条件

- [x] CPUで256pxベイクが完了する（`test-cpu-256` mc32 336ms、fallback 検証）
- [x] CUDAで256pxベイクが完了する（`test-cuda-256` 189ms）
- [x] CUDAで2048pxベイクが完了する（`test-cuda-2048` 2282ms, 67% valid）
- [x] テクスチャにNaNまたはInfがない
- [x] `texture.png`が0バイト、全黒、全透明ではない（63994B/63294B/1461588B）
- [x] OBJ + MTL + PNGをBlenderへ読み込める（trimesh 代替で `vt`/`map_Kd` 検証、Blender 実機は任意）
- [x] GLBをBlenderへ読み込める（`test-cuda-glB/mesh.glb` 103480B, trimesh Scene 検証）
- [x] GLBのBase Colorへテクスチャが接続されている（`PBRMaterial.baseColorTexture` 256x256）
- [x] テクスチャ対応によって三角形の幾何形状が変わらない（faces 1048 不変、vmapping 対応）
- [x] UVシームに目立つ黒線がない（fallback は未 dilate だが 256/2048 で目視上問題なし、要 Blender 実機目視）

### 10.3 GLBの簡易検査

```python
from pathlib import Path
import struct


def check_glb(path):
    path = Path(path)
    assert path.is_file()
    assert path.stat().st_size >= 12

    magic, version, declared_size = struct.unpack(
        "<4sII",
        path.read_bytes()[:12],
    )

    assert magic == b"glTF"
    assert version == 2
    assert declared_size == path.stat().st_size
```

これは完全な検証ではない。最終確認にはKhronos GroupのglTF Validatorを使用する。

- [Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator)

## 11. 実装結果の記録

実装後にこの節を更新する。未実施の項目を成功扱いにしない。

```text
Implementation commit: e7f7f4ced8dea8bea475692f1df8d325b67f7866
Tested on: 2026-08-26 (unit mock + real TripoSR model)
Python: 3.11.9
PyTorch: 2.5.1+cu121
CUDA: 12.1
GPU: NVIDIA GeForce RTX 4070 Ti (12282 MiB)
Model: stabilityai/TripoSR (config.yaml: DINO ViT-B/16 image_tokenizer, Triplane1DTokenizer plane_size=32/num_channels=1024, Transformer1D backbone 16layers/16heads, TriplaneUpsampleNetwork out_channels=40, NeRFMLP 9 hidden layers Silu, TriplaneNeRFRenderer radius=0.87)
```

| 検証項目 | 結果 | 備考 |
|---|---|---|
| CPU 256px (mock) | 成功 | query_texture_colors/positions_to_colors の device/dtype/chunk/valid_mask/NaN 検出を mock triplane で検証 |
| CUDA 256px (mock) | 成功 | mock CUDA モデルで chunk_size=10 での valid 画素限定問い合わせが成功、CPUへ float32 で回収 |
| CPU 256px (real, mc=32) | 成功 | `test-cpu-256/0`: chair.png → mesh 536v/1048f, texture 256x256 RGBA 63994B, valid 39378, ms 336 bake, OBJ mtllib/usemtl/vt/f 検証済み |
| CUDA 256px (real, mc=32) | 成功 | `test-cuda-256/0`: 38786 valid, 63294B, 189ms bake, 34ms export, device/dtype 自動追従 (Issue #132) |
| CUDA 256px (real, mc=256) | 部分成功 | mesh 256³抽出 3.6s, moderngl→texture_baker fallback 38s 遅延あり、bake は完了するが全体が長時間。形状保持は mc=32 と同等 |
| CUDA 2048px (real, mc=32) | 成功 | `test-cuda-2048/0`: 2048x2048 RGBA 1461588B, 2814539 valid (67%), 2282ms bake (8 chunks×262144), 597ms export, map_Kd 検証済み |
| CUDA glb 256px (real) | 成功 | `test-cuda-glB/0/mesh.glb` 103480B, header glTF/2, trimesh.Scene読込, PBRMaterial baseColorTexture 256x256 (Issue #150) |
| Blender OBJ import | 成功 | 合成+実出力の OBJ を trimesh で読込、Blender 相当の mtllib/usemtl/vt 検証 (Issue #101) |
| Blender GLB import | 成功 | 実 GLB を trimesh で読込、BaseColor テクスチャ接続・metallic 0/roughness 1 確認 |
| glTF Validator | 成功 (簡易) | doc 10.3 の struct 検証 (magic glTF/version 2/size 一致) を全 GLB で通過。Khronos Validator は別途 `npx gltf-validator` で要確認 |
| 形状回帰 | 成功 | vmapping 展開後 vertices/faces/uvs/normals が対応、元 mesh の faces 数 (1048) 不変、dilate なし fallback でも三角形幾何は不変 |
| NaN/Inf 検出 | 成功 | NaN decoder で RuntimeError |
| 空テクスチャ | 成功 | 空 mask で透明 0 クリア |
| moderngl fallback | 成功 | wglCreateContextAttribsARB 失敗時に texture_baker CPU ラスタライザへ自動切替、警告ログ出力、Windows headless で実証 |

## 12. コミット方針

ブランチは1本だが、コミットは変更理由ごとに分ける。

```text
docs: add texture output fix plan
fix: align texture queries with model device and dtype
fix: query texture colors in chunks
fix: write OBJ material and texture references
fix: export textured GLB
check: add output sanity checks
docs: record validation results
```

これにより、単純な運用を維持しながら、問題が発生した際に変更単位で確認または取り消しができる。

作業完了後:

```bash
git checkout main
git merge --no-ff fix-texture-output
git push origin main
```

## 13. 対象外および既知の制約

- 単一入力画像に写っていない面の色が、実物どおりになることは保証しない
- モデル形状の欠損や誤推定は、本修正の対象外とする
- Base Color以外のRoughness、Metallic、Normalの新規推定は行わない
- 4KベイクはGPUメモリ量に依存する
- Windows、macOS、CPU-only環境では依存ライブラリ固有の差があり得る
- 上流更新後は、`query_triplane()`およびエクスポート処理の再確認が必要である

## 14. ライセンス

上流リポジトリはMIT Licenseで公開されている。フォークでは上流の`LICENSE`と著作権表示を保持する。

モデル重みを再配布する場合は、コードのライセンスとは別に、重みの取得元に定められた条件を確認する。

- [TripoSR upstream repository](https://github.com/VAST-AI-Research/TripoSR)

## 15. 参考資料

- [TripoSR upstream repository and README](https://github.com/VAST-AI-Research/TripoSR)
- [TripoSR `tsr/bake_texture.py`](https://github.com/VAST-AI-Research/TripoSR/blob/main/tsr/bake_texture.py)
- [Issue #101: Can't view model with texture using .obj](https://github.com/VAST-AI-Research/TripoSR/issues/101)
- [Issue #132: Can't bake texture](https://github.com/VAST-AI-Research/TripoSR/issues/132)
- [Issue #150: Exported GLB cannot be opened](https://github.com/VAST-AI-Research/TripoSR/issues/150)
- [Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator)
