from __future__ import annotations

#  Projeto 3 - CENA 1: cena base + amostragem multipla (MSAA)
#  Rodar de dentro da pasta python:   python main_proj3_base.py
#  Mouse: arrastar gira a camera (arcball)
#  q: sair

from typing import Any

import wgpu
from rendercanvas.glfw import RenderCanvas, loop

from cena_base import ObjetosBase, criar_camera, criar_luz, criar_shader_phong
from msaa_renderer import MSAA, MedidorQuadros, MsaaRenderer, criar_pipeline
from node import Node
from scene import Scene

canvas: Any
context: Any
renderer: MsaaRenderer
camera: Any
scene: Scene

medidor = MedidorQuadros()   # tempo entre quadros

def montar_cena (device: wgpu.GPUDevice, target_format: str, cnv: Any) -> None:
  global camera, scene
  camera = criar_camera(cnv)
  luz = criar_luz()
  shader = criar_shader_phong(device, luz)
  pipeline = criar_pipeline(shader, target_format, primitive={"cull_mode": "back"})

  obj = ObjetosBase(device, shader)
  # um unico pipeline (Phong + MSAA) herdado por todos os objetos
  scene = Scene(Node(pipeline, nodes=[obj.chao, obj.cubo, obj.esfera]))

def draw () -> None:
  ms = medidor.quadro()
  if ms is not None:
    canvas.set_title(f"Cena 1 - base (MSAA {MSAA}x) - {ms:.1f} ms/quadro ({1000.0 / ms:.0f} quadros/s)")
  renderer.render(context.get_current_texture(), scene, camera)


def on_key (event: Any) -> None:
  if event["key"] == "q":
    canvas.close()


def main () -> None:
  global canvas, context, renderer
  canvas = RenderCanvas(size=(900, 650), title=f"Cena 1 - base (MSAA {MSAA}x)",
                        update_mode="continuous", max_fps=60)
  adapter = wgpu.gpu.request_adapter_sync()
  device = adapter.request_device_sync()
  context = canvas.get_context("wgpu")
  target_format = context.get_preferred_format(device.adapter)
  context.configure(device=device, format=target_format)

  renderer = MsaaRenderer(device, target_format, clear_value=(0.85, 0.9, 1.0, 1.0))
  montar_cena(device, target_format, canvas)

  canvas.add_event_handler(on_key, "key_down")
  canvas.request_draw(draw)
  loop.run()


if __name__ == "__main__":
  main()