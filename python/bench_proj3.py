from __future__ import annotations

#Medicao de desempenho (para o relatorio)

import importlib
import time
from typing import Any

import numpy as np
import wgpu

import msaa_renderer

LARGURA, ALTURA = 900, 650
QUADROS = 300
AQUECIMENTO = 30
FORMATO = "rgba8unorm-srgb"
CENAS = [("Cena 1 - base", "main_proj3_base"),
         ("Cena 2 - luminaria e sombra", "main_proj3_luxor"),
         ("Cena 3 - reflexao de ambiente", "main_proj3_reflexo")]


class CanvasFalso:
  """So o que criar_camera precisa de um canvas."""
  def add_event_handler (self, *a: Any, **k: Any) -> None: pass
  def get_logical_size (self) -> tuple[int, int]: return (LARGURA, ALTURA)
  def set_title (self, t: str) -> None: pass
  def close (self) -> None: pass


def medir (device: wgpu.GPUDevice, nome_modulo: str, amostras: int, variante: Any = None) -> float:
  msaa_renderer.MSAA = amostras
  mod = importlib.reload(importlib.import_module(nome_modulo))
  mod.canvas = CanvasFalso()
  mod.montar_cena(device, FORMATO, mod.canvas)
  if variante is not None:
    variante(mod.scene.get_root())      # tira um no do grafo para isolar uma tecnica
  renderer = msaa_renderer.MsaaRenderer(device, FORMATO)
  tex = device.create_texture(size=(LARGURA, ALTURA, 1), format=FORMATO,
                              usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)

  def sincronizar () -> None:
    device.queue.read_texture({"texture": tex, "origin": (0, 0, 0)},
                              {"bytes_per_row": LARGURA * 4, "rows_per_image": ALTURA},
                              (1, 1, 1))

  for _ in range(AQUECIMENTO):
    renderer.render(tex, mod.scene, mod.camera)
  sincronizar()
  t0 = time.perf_counter()
  for _ in range(QUADROS):
    renderer.render(tex, mod.scene, mod.camera)
  sincronizar()
  return (time.perf_counter() - t0) / QUADROS * 1000.0


def tempo_animacao (nome_modulo: str, device: wgpu.GPUDevice) -> float:
  """Custo em CPU da atualizacao da luminaria durante um pulo (j):
  ms por chamada de atualizar(dt), so a logica, sem desenhar."""
  msaa_renderer.MSAA = 4
  mod = importlib.reload(importlib.import_module(nome_modulo))
  mod.canvas = CanvasFalso()
  mod.montar_cena(device, FORMATO, mod.canvas)
  mod.on_key({"key": "d"})
  mod.on_key({"key": "j"})
  n = 0
  t0 = time.perf_counter()
  while mod.motor.curr_anim is not None or n == 0:
    mod.atualizar(1.0 / 60.0)
    n += 1
    if n > 1000:
      break
  return (time.perf_counter() - t0) / n * 1000.0


def main () -> None:
  adapter = wgpu.gpu.request_adapter_sync()
  info = adapter.info
  print(f"Placa de video: {info.get('device', '?')} ({info.get('adapter_type', '?')}, {info.get('backend_type', '?')})")
  print(f"Imagem {LARGURA} x {ALTURA}, {QUADROS} quadros por medicao\n")
  device = adapter.request_device_sync()
  print("| Cena | MSAA 1x (ms/quadro) | MSAA 4x (ms/quadro) | Custo do 4x |")
  print("| --- | --- | --- | --- |")
  for titulo, modulo in CENAS:
    t1 = medir(device, modulo, 1)
    t4 = medir(device, modulo, 4)
    print(f"| {titulo} | {t1:.2f} | {t4:.2f} | {100.0 * (t4 / t1 - 1.0):+.0f}% |")

  # custo de cada tecnica: a mesma cena, com MSAA 4x, com e sem o no da tecnica
  print("\n| Tecnica | Com (ms/quadro) | Sem (ms/quadro) | Custo da tecnica |")
  print("| --- | --- | --- | --- |")
  tira_ultimo = lambda raiz: setattr(raiz, "nodes", raiz.nodes[:-1])
  tira_primeiro = lambda raiz: setattr(raiz, "nodes", raiz.nodes[1:])
  for titulo, modulo, variante in [("Sombra planar (cena 2)", "main_proj3_luxor", tira_ultimo),
                                   ("Esfera espelhada (cena 3)", "main_proj3_reflexo", tira_ultimo),
                                   ("Skybox (cena 3)", "main_proj3_reflexo", tira_primeiro)]:
    com = medir(device, modulo, 4)
    sem = medir(device, modulo, 4, variante)
    print(f"| {titulo} | {com:.2f} | {sem:.2f} | {com - sem:+.2f} ms |")

  print(f"\nAnimacao da luminaria (CPU, durante um pulo): {tempo_animacao('main_proj3_luxor', device):.3f} ms por atualizacao")


if __name__ == "__main__":
  main()