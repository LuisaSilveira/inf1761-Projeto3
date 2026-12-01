from __future__ import annotations

# =====================================================================
#  Projeto 3 - Renderer com amostragem multipla (MSAA) e stencil
# ---------------------------------------------------------------------
#  Faz o mesmo que renderer.py do framework (uma passada: encoder ->
#  render pass -> travessia do grafo -> submit), com duas diferencas:
#
#  1) MSAA (slides "Amostragem Multipla"): a cena e desenhada numa
#     textura TEMPORARIA multiamostrada (sample_count = MSAA). Ao fim da
#     passada o hardware faz o "resolve" (media das amostras de cada
#     pixel) direto na textura da janela, indicada em "resolve_target".
#     A textura de profundidade tambem precisa ter MSAA amostras.
#
#  2) Stencil: o buffer de profundidade usa o formato
#     "depth24plus-stencil8" (24 bits de z + 8 bits de stencil),
#     necessario para a sombra planar da cena 2.
#
#  IMPORTANTE: a contagem de amostras e o formato de profundidade fazem
#  parte do estado IMUTAVEL do Pipeline, entao TODO pipeline usado com
#  este renderer deve ser criado pela funcao criar_pipeline abaixo.
# =====================================================================

import time
from typing import TYPE_CHECKING

import wgpu

from pipeline import Pipeline

if TYPE_CHECKING:
  from camera import Camera
  from scene import Scene
  from shader import Shader

# Numero de amostras por pixel. 4 = MSAA 4x ; 1 = sem antialiasing
# (para comparar no relatorio, basta trocar este valor e rodar de novo).
MSAA = 4

# profundidade (24 bits) + stencil (8 bits) no mesmo buffer
FORMATO_PROFUNDIDADE = "depth24plus-stencil8"


def criar_pipeline (shader: Shader, target_format: str,
                    primitive: dict | None = None,
                    depth_stencil: dict | None = None,
                    blend: dict | None = None,
                    stencil_reference: int | None = None) -> Pipeline:
  """Cria um Pipeline do framework ja com multisample={"count": MSAA} e
  com o formato de profundidade+stencil deste renderer. Os demais
  parametros sao repassados (e sobrepoem os defaults)."""
  ds = {"format": FORMATO_PROFUNDIDADE}
  if depth_stencil:
    ds.update(depth_stencil)
  return Pipeline(shader=shader, target_format=target_format,
                  primitive=primitive, depth_stencil=ds,
                  multisample={"count": MSAA}, blend=blend,
                  stencil_reference=stencil_reference)


class MedidorQuadros:
  """Mede o tempo entre quadros, como nos slides de animacao do professor
  (time.perf_counter a cada quadro). A cada segundo devolve a media em ms."""

  def __init__ (self) -> None:
    self.inicio = time.perf_counter()
    self.quadros = 0

  def quadro (self) -> float | None:
    """Chame uma vez por quadro. Devolve ms/quadro a cada ~1 s; senao None."""
    self.quadros += 1
    agora = time.perf_counter()
    if agora - self.inicio < 1.0:
      return None
    ms = (agora - self.inicio) / self.quadros * 1000.0
    self.inicio, self.quadros = agora, 0
    return ms


class MsaaRenderer:
  """Renderer de uma passada com MSAA e buffer de stencil."""

  def __init__ (self, device: wgpu.GPUDevice, target_format: str,
                clear_value: tuple[float, float, float, float] = (1, 1, 1, 1)) -> None:
    self.device = device
    self.target_format = target_format
    self.clear_value = clear_value
    self._size: tuple[int, int] | None = None
    self._msaa_view: wgpu.GPUTextureView | None = None
    self._depth_view: wgpu.GPUTextureView | None = None

  def _garantir_texturas (self, size: tuple[int, int]) -> None:
    """(Re)cria a textura de cor multiamostrada e a de profundidade/stencil
    quando o tamanho da janela muda."""
    if self._size == size:
      return
    self._size = size
    if MSAA > 1:
      # textura temporaria: MSAA cores por pixel (nunca vai para a tela)
      msaa_tex = self.device.create_texture(
        size=(size[0], size[1], 1), format=self.target_format,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT, sample_count=MSAA,
      )
      self._msaa_view = msaa_tex.create_view()
    # profundidade/stencil: precisa ter a MESMA contagem de amostras
    depth_tex = self.device.create_texture(
      size=(size[0], size[1], 1), format=FORMATO_PROFUNDIDADE,
      usage=wgpu.TextureUsage.RENDER_ATTACHMENT, sample_count=MSAA,
    )
    self._depth_view = depth_tex.create_view()

  def render (self, target_texture: wgpu.GPUTexture, scene: Scene, camera: Camera) -> None:
    size = (target_texture.width, target_texture.height)
    self._garantir_texturas(size)

    if MSAA > 1:
      # desenha nas amostras; o resolve grava 1 cor por pixel na janela
      color_attachment = {
        "view": self._msaa_view,
        "resolve_target": target_texture.create_view(),
        "clear_value": self.clear_value,
        "load_op": "clear", "store_op": "store",
      }
    else:
      color_attachment = {
        "view": target_texture.create_view(),
        "clear_value": self.clear_value,
        "load_op": "clear", "store_op": "store",
      }

    encoder = self.device.create_command_encoder()
    render_pass = encoder.begin_render_pass(
      color_attachments=[color_attachment],
      depth_stencil_attachment={
        "view": self._depth_view,
        "depth_clear_value": 1.0, "depth_load_op": "clear", "depth_store_op": "store",
        "stencil_clear_value": 0, "stencil_load_op": "clear", "stencil_store_op": "store",
      },
    )
    from state import State
    st = State(camera, self.device, render_pass, size)
    scene.render(st)
    for shd in st.get_matrix_shaders():
      shd.flush_matrices()
    render_pass.end()
    self.device.queue.submit([encoder.finish()])