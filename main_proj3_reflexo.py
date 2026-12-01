from __future__ import annotations

#  Projeto 3 - CENA 3: reflexao de ambiente (environment mapping)
#  Rodar de dentro da pasta python:   python main_proj3_reflexo.py
#  Mouse: arcball (gire para ver o reflexo mudar)
#  q: sair
#
#  - Skybox: cubo centrado na camera com o cubemap images/skybox.jpg.
#  - Esfera espelhada: shader envmap.wgsl amostra o mesmo cubemap na
#    direcao refletida r = reflect(-v, n).
#  - Cubo e chao: Phong normal da cena base.

import os
from typing import Any

import wgpu
from rendercanvas.glfw import RenderCanvas, loop

from cena_base import (IMAGENS, SHADERS, ObjetosBase, criar_camera, criar_luz,
                       criar_shader_phong)
from msaa_renderer import MSAA, MedidorQuadros, MsaaRenderer, criar_pipeline
from node import Node
from phongmaterial import PhongMaterial
from sampler import Sampler
from scene import Scene
from shader import Shader
from skybox import SkyBox, SkyBoxTransform
from texcube import TexCube
from textureset import TextureSet

canvas: Any
context: Any
renderer: MsaaRenderer
camera: Any
scene: Scene

medidor = MedidorQuadros()   # tempo entre quadros

VB_POSICAO = {"array_stride": 3 * 4, "step_mode": "vertex",
              "attributes": [{"format": "float32x3", "offset": 0, "var_name": "coord"}]}
VB_NORMAL = {"array_stride": 3 * 4, "step_mode": "vertex",
             "attributes": [{"format": "float32x3", "offset": 0, "var_name": "normal"}]}


def montar_cena (device: wgpu.GPUDevice, target_format: str, cnv: Any) -> None:
  global camera, scene
  camera = criar_camera(cnv)
  luz = criar_luz()
  shader = criar_shader_phong(device, luz)
  pipe_phong = criar_pipeline(shader, target_format, primitive={"cull_mode": "back"})
  obj = ObjetosBase(device, shader)

  # ---- cubemap: carregado UMA vez, usado pela skybox e pela esfera ----
  cubemap = TexCube(device, "env_texture", os.path.join(IMAGENS, "skybox.jpg"))
  amostrador = Sampler(device, "env_sampler",
                       address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge")

  # ---- skybox: nao grava profundidade, fica sempre atras de tudo ----
  shd_sky = Shader(device, os.path.join(SHADERS, "proj3", "skybox.wgsl"))
  shd_sky.set_vertex_buffers([VB_POSICAO])
  pipe_sky = criar_pipeline(shd_sky, target_format, primitive={"cull_mode": "none"},
                            depth_stencil={"depth_write_enabled": False})
  ts_sky = TextureSet([cubemap, amostrador])
  shd_sky.add_texture_set(ts_sky)
  no_sky = Node(pipe_sky, SkyBoxTransform(), [ts_sky], [SkyBox(device)])

  # ---- esfera espelhada: mesma posicao/forma da esfera da cena base ----
  shd_env = Shader(device, os.path.join(SHADERS, "proj3", "envmap.wgsl"), space="world")
  shd_env.set_vertex_buffers([VB_POSICAO, VB_NORMAL])
  shd_env.set_value("refletividade", 0.9)   # 90% reflexo + 10% cor-base
  pipe_env = criar_pipeline(shd_env, target_format, primitive={"cull_mode": "back"})
  prata = PhongMaterial(0.8, 0.8, 0.85)
  shd_env.add_material(prata)
  ts_env = TextureSet([cubemap, amostrador])
  shd_env.add_texture_set(ts_env)
  no_espelho = Node(pipe_env, obj.esfera.trf, [prata, ts_env], [obj.esfera_shape])

  # skybox primeiro (fundo), depois os objetos
  scene = Scene(Node(None, nodes=[
    no_sky,
    Node(pipe_phong, nodes=[obj.chao, obj.cubo]),
    no_espelho,
  ]))


def draw () -> None:
  ms = medidor.quadro()
  if ms is not None:
    canvas.set_title(f"Cena 3 - reflexao de ambiente (MSAA {MSAA}x) - {ms:.1f} ms/quadro ({1000.0 / ms:.0f} quadros/s)")
  renderer.render(context.get_current_texture(), scene, camera)


def on_key (event: Any) -> None:
  if event["key"] == "q":
    canvas.close()


def main () -> None:
  global canvas, context, renderer
  canvas = RenderCanvas(size=(900, 650), title=f"Cena 3 - reflexao de ambiente (MSAA {MSAA}x)",
                        update_mode="continuous", max_fps=60)
  adapter = wgpu.gpu.request_adapter_sync()
  device = adapter.request_device_sync()
  context = canvas.get_context("wgpu")
  target_format = context.get_preferred_format(device.adapter)
  context.configure(device=device, format=target_format)

  renderer = MsaaRenderer(device, target_format, clear_value=(0.0, 0.0, 0.0, 1.0))
  montar_cena(device, target_format, canvas)

  canvas.add_event_handler(on_key, "key_down")
  canvas.request_draw(draw)
  loop.run()


if __name__ == "__main__":
  main()