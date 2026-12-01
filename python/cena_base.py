from __future__ import annotations

#  Projeto 3 - Cena base (compartilhada pelas 3 cenas)


import os
from typing import Any

import graphics_math as gm
import wgpu

from camera3d import Camera3D
from cube import Cube
from node import Node
from phongmaterial import PhongMaterial
from pointlight import PointLight
from shader import Shader
from sphere import Sphere
from transform import Transform

# caminhos absolutos: funciona de qualquer pasta de onde se rode o script
PYTHON_DIR = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(PYTHON_DIR)
SHADERS = os.path.join(RAIZ, "shaders")
IMAGENS = os.path.join(RAIZ, "images")

# posicao da luz pontual no mundo (usada tambem pela sombra planar)
POS_LUZ = (3.0, 7.0, 4.0)


def criar_camera (canvas: Any) -> Camera3D:
  """Camera perspectiva olhando para o centro da cena, com arcball
  (arrastar com o mouse gira a cena)."""
  camera = Camera3D(0.0, 3.5, 8.0)
  camera.set_center(0.0, 0.7, 0.0)
  arcball = camera.create_arcball()
  arcball.attach(canvas)
  return camera


def criar_luz () -> PointLight:
  """Luz pontual em coordenadas de mundo."""
  return PointLight(*POS_LUZ, space="world")


def criar_shader_phong (device: wgpu.GPUDevice, luz: PointLight) -> Shader:
  """Shader Blinn-Phong por fragmento, com a luz pontual, no espaco do
  mundo. Recebe posicao (coord) e normal de cada vertice."""
  shader = Shader(device, os.path.join(SHADERS, "ilum_frag", "lit.wgsl"),
                  light=luz, space="world")
  shader.set_vertex_buffers([
    {"array_stride": 3 * 4, "step_mode": "vertex",
     "attributes": [{"format": "float32x3", "offset": 0, "var_name": "coord"}]},
    {"array_stride": 3 * 4, "step_mode": "vertex",
     "attributes": [{"format": "float32x3", "offset": 0, "var_name": "normal"}]},
  ])
  return shader


class ObjetosBase:
  """Chao, cubo e esfera da cena base (nos sem pipeline).
  Os materiais ja ficam registrados no shader Phong recebido."""

  def __init__ (self, device: wgpu.GPUDevice, shader_phong: Shader) -> None:
    cube = Cube(device)      # cubo unitario: x,z em [-0.5,0.5], y em [0,1]
    sphere = Sphere(device)  # esfera unitaria centrada na origem

    cinza = PhongMaterial(0.65, 0.65, 0.65)
    cinza.set_specular(0.2, 0.2, 0.2)
    vermelho = PhongMaterial(0.85, 0.15, 0.15)
    azul = PhongMaterial(0.15, 0.35, 0.85)
    self.materiais = [cinza, vermelho, azul]
    for m in self.materiais:
      shader_phong.add_material(m)

    # Transform multiplica a direita: a ULTIMA chamada e a primeira
    # aplicada ao objeto. Ex.: chao = translada( escala(cubo) ).
    trf_chao = Transform()
    trf_chao.translate(0.0, -0.1, 0.0)   # topo do chao em y = 0
    trf_chao.scale(16.0, 0.1, 16.0)      # placa 16 x 0.1 x 16
    self.chao = Node(None, trf_chao, [cinza], [cube])

    trf_cubo = Transform()
    trf_cubo.translate(-2.5, 0.0, -1.0)
    trf_cubo.rotate(30.0, 0.0, 1.0, 0.0)
    trf_cubo.scale(1.2, 1.2, 1.2)
    self.cubo = Node(None, trf_cubo, [vermelho], [cube])

    trf_esfera = Transform()
    trf_esfera.translate(2.5, 0.8, -1.0)  # apoiada no chao (raio 0.8)
    trf_esfera.scale(0.8, 0.8, 0.8)
    self.esfera = Node(None, trf_esfera, [azul], [sphere])
    self.esfera_shape = sphere