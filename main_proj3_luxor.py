from __future__ import annotations

#  Projeto 3 - CENA 2: luminaria animada + sombra planar com stencil
#  Rodar de dentro da pasta python:   python main_proj3_luxor.py
#
#  Teclas:
#    d          abaixar (precisa estar abaixada para pular)
#    u          levantar
#    z / x      girar a cabeca (esquerda / direita), de forma suave
#    j          pulo na direção da cabeça (movimento novo)
#    a          liga/desliga a demonstração
#    0          luminaria volta ao ponto de partida (em pe, olhando para a camera)
#    <- / ->    CAMERA: orbita em volta da cena
#    cima/baixo CAMERA: aproxima / afasta (zoom)
#    r          camera volta ao ponto de vista inicial
#    1 / 2      mover a luz em x (a sombra acompanha)
#    q          sair            mouse: arcball

import math
import os
import time
from typing import Any

import graphics_math as gm
import numpy as np
import wgpu
from rendercanvas.glfw import RenderCanvas, loop

from cena_base import (PYTHON_DIR, POS_LUZ, SHADERS, ObjetosBase,
                       criar_camera, criar_luz, criar_shader_phong)
from luxor.luxor import Luxor
from luxor.animation import Animation
from luxor.cubicinterpolator import CubicInterpolator
from luxor.movement import Movement
from msaa_renderer import MSAA, MedidorQuadros, MsaaRenderer, criar_pipeline
from node import Node
from scene import Scene
from shader import Shader
from transform import Transform

# ---------------------------------------------------------------------
# 1. CONSTANTES E ESTADO
# ---------------------------------------------------------------------

# camera
VEL_ORBITA = 50.0                # graus por segundo
VEL_ZOOM = 0.6                   # fracao da distancia por segundo
ZOOM_MIN, ZOOM_MAX = -0.9, 0.55  # limites do zoom acumulado
ZOOM_INICIAL = -0.3              # a cena 2 comeca um pouco mais afastada

# cabeca
K_CABECA = 10.0                  # rapidez do giro suave da cabeca (1/s)
PASSO_CABECA = 10.0              # graus por toque em z / x

# luminaria e chao (a placa tem 16 x 16: vai de -8 a +8)
POS_INICIAL_LUM = (0.0, -1.5)    # (x, z) da luminaria no mundo (ver montar_cena)
ESCALA_LUM = 0.04                # o modelo tem ~65 unidades de altura
ALCANCE_PULO = 90.0              # deslocamento de um pulo, em unidades do modelo
LIMITE_CHAO = 7.0                # a demonstracao (a) para antes de passar disso

# plano do chao: y = 0  ->  (a,b,c,d) = (0,1,0,0). A sombra e projetada
# um pouquinho acima (y = 0.01) para nao brigar com o chao no z-buffer.
PLANO_SOMBRA = np.array([0.0, 1.0, 0.0, -0.01], dtype=np.float32)

canvas: Any
context: Any
renderer: MsaaRenderer
camera: Any
scene: Scene
motor: Any                       # motor de animacao do Luxor (framework)
luz: Any
trf_sombra: Transform
pos_luz = list(POS_LUZ)
ultimo_t = 0.0

medidor = MedidorQuadros()       # tempo entre quadros

demo_ligada = False              # demonstracao automatica (tecla a) ligada?
fila: list[str] = []             # passos pendentes (a e 0 colocam passos aqui)
resto_cabeca = 0.0               # quanto a cabeca ainda vai girar (graus), suavemente
teclas_camera: set[str] = set()  # setas atualmente pressionadas
zoom_total = 0.0                 # zoom acumulado
pose_repouso: list = []          # (transform, matriz) das juntas da luminaria em pe


# ---------------------------------------------------------------------
# 2. SOMBRA PLANAR
# ---------------------------------------------------------------------

def matriz_sombra (plano: np.ndarray, luz_pos: list[float]) -> np.ndarray:
  """Matriz de projecao planar a partir de uma luz pontual L sobre o
  plano p = (a,b,c,d):  S = (p . L) I - L p^T.
  Leva cada ponto x para a intersecao do raio L->x com o plano."""
  L = np.array([luz_pos[0], luz_pos[1], luz_pos[2], 1.0], dtype=np.float32)
  return (np.dot(plano, L) * np.eye(4, dtype=np.float32) - np.outer(L, plano)).astype(np.float32)


class NoSombra (Node):
  """No que desenha uma subarvore JA existente (sem virar pai dela),
  com o seu proprio pipeline e transformacao. Assim os objetos sao
  desenhados duas vezes: normal e achatados como sombra."""

  def __init__ (self, pipeline: Any, trf: Transform, alvo: Node) -> None:
    super().__init__(pipeline, trf)
    self.alvo = alvo

  def render (self, st: Any) -> None:
    self.pipeline.load(st)
    self.trf.load(st)
    self.alvo.render(st)
    self.trf.unload(st)
    self.pipeline.unload(st)


def mover_luz (dx: float) -> None:
  """Move a luz e recalcula a matriz de sombra."""
  pos_luz[0] += dx
  luz.set_position(*pos_luz)
  trf_sombra.load_identity()
  trf_sombra.mult_matrix(matriz_sombra(PLANO_SOMBRA, pos_luz))


# ---------------------------------------------------------------------
# 3. MOVIMENTO NOVO (j): pular na direcao da cabeca
# ---------------------------------------------------------------------

def suave (graus: float) -> CubicInterpolator:
  """Curva de entrada e saida suaves ("ease in-out", smoothstep) de 0 ate
  `graus` em torno de Y: Hermite cubica com tangentes nulas nas pontas.
  Comeca e termina devagar; no meio e mais rapida (movimento natural)."""
  zero = gm.vec3(0.0, 0.0, 0.0)
  return CubicInterpolator(zero, zero, gm.vec3(0.0, graus, 0.0), zero)


def jump_to_head (motor: Any) -> bool:
  """Movimento novo (estilo Pixar): pula NA DIRECAO PARA ONDE A CABECA
  OLHA. Em tempos:
    1) pausa curta de antecipacao (a luminaria "pensa" no salto);
    2) VIRAR: o corpo gira ate a direcao da cabeca, com saida e chegada
       suaves; a cupula "desgira" o mesmo tanto (a cabeca continua olhando
       para o alvo e o corpo a alcanca). O tempo cresce com o angulo;
    3) ASSENTAR: o corpo passa um pouco do alvo (8%) e volta (continuacao
       do movimento, "follow through");
    4) o salto original do framework (agacha, sobe, desce, assenta), que
       ja sai na direcao nova, porque as translacoes do salto sao locais
       a raiz (trf_all).
  So aceita com a luminaria abaixada e sem animacao em curso (regra da
  maquina de estados do motor)."""
  global resto_cabeca
  if motor.curr_anim or motor.status != "down":
    return False
  atual = motor.head_angle                 # quanto a cupula ja esta girada em relacao ao corpo
  alvo = atual + resto_cabeca              # para onde a cabeca quer olhar (incluindo o giro suave pendente)
  resto_cabeca = 0.0

  # pausa de antecipacao, SEM canais (nao move nada). Existe por causa
  # do Animation do framework: ao terminar, ele devolve o tempo que
  # sobrou ao PRIMEIRO movimento da lista. Se esse fosse o "virar",
  # o corpo giraria um pouco a mais no ultimo quadro. Uma pausa maior
  # que o maior dt absorve essa sobra sem efeito.
  movimentos = [Movement(0.15)]

  if abs(alvo) > 1.0 or abs(atual) > 1.0:
    passa = 0.08 * alvo                    # quanto o corpo passa do alvo
    passa_c = 0.08 * atual                 # a cupula faz o mesmo, ao contrario
    T = 0.35 + 0.35 * min(abs(alvo), 180.0) / 180.0
    virar = Movement(T)
    virar.add_rotation(motor.trf_all, suave(alvo + passa))
    virar.add_rotation(motor.trf_cupula, suave(-(atual + passa_c)))
    assentar = Movement(0.18)
    assentar.add_rotation(motor.trf_all, suave(-passa))
    assentar.add_rotation(motor.trf_cupula, suave(passa_c))
    movimentos += [virar, assentar]
  motor.head_angle = 0.0                   # a cabeca termina alinhada com o corpo

  motor.curr_anim = Animation(movimentos + motor.jump_forward_anim.moves)
  motor.reverse = False
  motor.status = "down"                    # termina abaixada, como o salto original
  return True


def aterrissagem_prevista () -> tuple[float, float]:
  """Onde a luminaria (x, z no mundo) vai cair se pular AGORA na direcao
  da cabeca. A matriz de trf_all guarda a posicao e a orientacao atuais do
  corpo; o pulo gira o corpo ate a cabeca e anda 90 unidades do modelo
  para a frente."""
  M = motor.trf_all.get_matrix()
  rot = gm.rotate(gm.mat4(1.0), gm.radians(motor.head_angle + resto_cabeca), gm.vec3(0.0, 1.0, 0.0))
  d = M[:3, :3] @ (rot[:3, :3] @ gm.vec3(0.0, 0.0, ALCANCE_PULO))
  x = POS_INICIAL_LUM[0] + ESCALA_LUM * (M[0, 3] + d[0])
  z = POS_INICIAL_LUM[1] + ESCALA_LUM * (M[2, 3] + d[2])
  return float(x), float(z)


def sai_do_chao () -> bool:
  """O proximo pulo na direcao da cabeca cairia fora do chao?"""
  x, z = aterrissagem_prevista()
  return abs(x) > LIMITE_CHAO or abs(z) > LIMITE_CHAO


# ---------------------------------------------------------------------
# 4. MONTAGEM DA CENA
# ---------------------------------------------------------------------

def criar_luminaria (device: wgpu.GPUDevice) -> Luxor:
  """O Luxor do framework abre as malhas com caminho relativo
  '../../meshes/...', pensado para rodar de dentro de python/luxor.
  Entramos nessa pasta so durante a carga, sem alterar o framework."""
  antes = os.getcwd()
  os.chdir(os.path.join(PYTHON_DIR, "luxor"))
  try:
    return Luxor(device)
  finally:
    os.chdir(antes)


def guardar_repouso () -> None:
  """Guarda a matriz de cada junta da luminaria em pe (pose inicial)."""
  global pose_repouso
  juntas = (motor.trf_base, motor.trf_haste1, motor.trf_haste2, motor.trf_haste3, motor.trf_cupula)
  pose_repouso = [(t, np.array(t.get_matrix(), dtype=np.float32).copy()) for t in juntas]


def montar_cena (device: wgpu.GPUDevice, target_format: str, cnv: Any) -> None:
  global camera, scene, motor, luz, trf_sombra
  camera = criar_camera(cnv)
  dar_zoom(ZOOM_INICIAL)   # comeca mais afastada: a luminaria pula bastante
  luz = criar_luz()
  shader = criar_shader_phong(device, luz)
  obj = ObjetosBase(device, shader)

  # ---- luminaria (modelo de ~65 unidades de altura -> escala 0.04) ----
  luxor = criar_luminaria(device)
  for m in luxor.get_materials():
    shader.add_material(m)
  motor = luxor.get_engine()   # o motor original do Luxor, sem criar outro
  guardar_repouso()            # pose das juntas em pe, para corrigir a deriva (ver corrigir_deriva)
  trf_lum = Transform()
  trf_lum.translate(POS_INICIAL_LUM[0], 0.0, POS_INICIAL_LUM[1])
  trf_lum.scale(ESCALA_LUM, ESCALA_LUM, ESCALA_LUM)
  no_luminaria = Node(None, trf_lum, nodes=[luxor.get_node()])

  # ---- pipelines (todos com MSAA e stencil, via criar_pipeline) ----
  # chao: sempre passa no stencil e SUBSTITUI o valor pela referencia 1
  marca_1 = {"compare": "always", "fail_op": "keep",
             "depth_fail_op": "keep", "pass_op": "replace"}
  pipe_chao = criar_pipeline(shader, target_format, primitive={"cull_mode": "back"},
                             depth_stencil={"stencil_front": marca_1, "stencil_back": marca_1},
                             stencil_reference=1)
  # objetos: Phong normal (stencil nao e usado)
  pipe_obj = criar_pipeline(shader, target_format, primitive={"cull_mode": "back"})

  # sombra: so desenha onde stencil == 1 (em cima do chao) e incrementa
  # para 2 ao passar -> o mesmo pixel nao recebe a sombra duas vezes
  shd_sombra = Shader(device, os.path.join(SHADERS, "proj3", "sombra.wgsl"), space="world")
  shd_sombra.set_vertex_buffers([
    {"array_stride": 3 * 4, "step_mode": "vertex",
     "attributes": [{"format": "float32x3", "offset": 0, "var_name": "coord"}]},
  ])
  shd_sombra.set_value("cor_sombra", gm.vec4(0.0, 0.0, 0.0, 0.5))
  so_no_chao = {"compare": "equal", "fail_op": "keep",
                "depth_fail_op": "keep", "pass_op": "increment-clamp"}
  pipe_sombra = criar_pipeline(
    shd_sombra, target_format,
    primitive={"cull_mode": "none"},          # o achatamento pode inverter a orientacao
    depth_stencil={"depth_write_enabled": False,
                   "stencil_front": so_no_chao, "stencil_back": so_no_chao},
    blend={"color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha", "operation": "add"},
           "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"}},
    stencil_reference=1)

  trf_sombra = Transform()
  trf_sombra.mult_matrix(matriz_sombra(PLANO_SOMBRA, pos_luz))

  # ---- grafo de cena (a ordem dos filhos e a ordem de desenho) ----
  objetos = Node(None, nodes=[obj.cubo, obj.esfera, no_luminaria])
  scene = Scene(Node(None, nodes=[
    Node(pipe_chao, nodes=[obj.chao]),            # 1) chao + stencil
    Node(pipe_obj, nodes=[objetos]),              # 2) objetos
    NoSombra(pipe_sombra, trf_sombra, objetos),   # 3) sombra
  ]))
  scene.add_engine(motor)


# ---------------------------------------------------------------------
# 5. CAMERA
# ---------------------------------------------------------------------

def orbitar (graus: float) -> None:
  """Gira a camera em volta da cena, em torno do eixo VERTICAL do mundo
  que passa pelo centro da cena (sem inclinar o horizonte). O arcball
  guarda uma matriz M, e view = M * look_at. Levamos o centro e o eixo
  vertical do mundo para o espaco da camera com a view atual e giramos
  em torno deles: M' = T(c) R(eixo) T(-c) * M."""
  arc = camera.get_arcball()
  view = camera.get_view_matrix()
  cx, cy, cz = camera.get_center()
  c = (view @ gm.vec4(float(cx), float(cy), float(cz), 1.0))[:3]   # centro, no espaco da camera
  eixo = (view @ gm.vec4(0.0, 1.0, 0.0, 0.0))[:3]                  # vertical do mundo, idem
  m = gm.mat4(1.0)
  m = gm.translate(m, c)
  m = gm.rotate(m, gm.radians(graus), eixo)
  m = gm.translate(m, -c)
  arc.mat = m @ arc.mat


def dar_zoom (delta: float) -> None:
  """Aproxima (delta > 0) ou afasta (delta < 0), em fracao da distancia
  da camera ao centro. O total fica limitado entre ZOOM_MIN e ZOOM_MAX."""
  global zoom_total
  novo = min(max(zoom_total + delta, ZOOM_MIN), ZOOM_MAX)
  camera.get_arcball().translate(0.0, 0.0, novo - zoom_total)
  zoom_total = novo


def mover_camera (dt: float) -> None:
  """Aplica, a cada quadro, o efeito das setas que estao pressionadas.
  Usar dt faz a velocidade independer da taxa de quadros."""
  if "ArrowLeft" in teclas_camera:
    orbitar(VEL_ORBITA * dt)
  if "ArrowRight" in teclas_camera:
    orbitar(-VEL_ORBITA * dt)
  if "ArrowUp" in teclas_camera:
    dar_zoom(VEL_ZOOM * dt)
  if "ArrowDown" in teclas_camera:
    dar_zoom(-VEL_ZOOM * dt)


def resetar_camera () -> None:
  """Volta ao ponto de vista inicial (descarta rotacao e zoom do arcball)."""
  global zoom_total
  camera.get_arcball().mat = gm.mat4(1.0)
  zoom_total = 0.0
  dar_zoom(ZOOM_INICIAL)


# ---------------------------------------------------------------------
# 6. CABECA E CORRECOES DO MOTOR DO FRAMEWORK
# ---------------------------------------------------------------------

def girar_cabeca (graus: float) -> None:
  """Pede um giro de `graus` para a cabeca. Ele nao acontece de uma vez:
  atualizar_cabeca() o executa aos poucos, a cada quadro."""
  global resto_cabeca
  resto_cabeca += graus


def atualizar_cabeca (dt: float) -> None:
  """Giro suave da cabeca: a cada quadro gira uma fracao do que falta
  (aproximacao exponencial: comeca rapido e desacelera ao chegar).
  So gira com a luminaria parada; durante uma animacao o pedido espera
  (o pulo, se vier, aproveita o que faltava)."""
  global resto_cabeca
  if motor.curr_anim is not None or resto_cabeca == 0.0:
    return
  passo = resto_cabeca * (1.0 - math.exp(-K_CABECA * dt))
  if abs(resto_cabeca) < 0.05:
    passo = resto_cabeca
  motor.turn_head(passo)       # do framework: gira a cupula e acumula em head_angle
  resto_cabeca -= passo


def atualizar_motor (dt: float) -> None:
  """Avanca as animacoes (scene.update) SEM deixar o giro da cabeca
  atrapalhar. O turn_head do framework acumula o giro na mesma matriz da
  cupula, e as animacoes de abaixar/saltar acrescentam rotacoes em X
  DEPOIS dele. Se a cabeca foi girada com a luminaria em pe, o abaixar
  passa a inclinar a cupula em torno do eixo ja girado: a cabeca olha para
  baixo (ate ~26 graus com a cabeca virada 90) e o giro fica errado.
  Solucao: durante a animacao, desfazemos o giro, deixamos a animacao
  agir e refazemos o giro. Assim o giro e sempre a ULTIMA rotacao e a
  cabeca gira em torno do eixo vertical, em qualquer pose."""
  giro = motor.head_angle if motor.curr_anim is not None else 0.0
  if giro != 0.0:
    motor.trf_cupula.rotate(-giro, 0.0, 1.0, 0.0)
  scene.update(dt)
  if giro != 0.0:
    motor.trf_cupula.rotate(giro, 0.0, 1.0, 0.0)


def corrigir_deriva () -> None:
  """Corrige um defeito do Animation do framework: quando uma animacao
  termina, o tempo que sobrou e aplicado a um movimento, que fica com o
  relogio interno fora de zero. A animacao reaproveitada (levantar e
  abaixar usam a MESMA, uma ao contrario da outra) comeca entao um pouco
  fora de lugar, e a cada ciclo as juntas se afastam alguns graus da
  pose inicial: a cupula vai "caindo" para baixo.
  Aqui, quando a luminaria esta parada: (1) zeramos os relogios dos
  movimentos; (2) se estiver em pe, restauramos a pose exata das juntas
  e reaplicamos so o giro da cabeca (head_angle)."""
  if motor.curr_anim is not None:
    return
  for anim in (motor.stand_down_anim, motor.jump_forward_anim):
    for mv in anim.moves:
      mv.t = 0.0
  if motor.status == "up":
    for t, mat in pose_repouso:
      t.load_identity()
      t.mult_matrix(mat)
    motor.trf_cupula.rotate(motor.head_angle, 0.0, 1.0, 0.0)


# ---------------------------------------------------------------------
# 7. FILA DE PASSOS (teclas a e 0)
# ---------------------------------------------------------------------

def executar_passo (p: str) -> None:
  """Executa um passo da fila. Usa os mesmos pedidos do teclado, com a
  mesma regra do motor (pedido fora do estado certo e ignorado)."""
  global demo_ligada
  if p == "abaixar":
    motor.stand_down()
  elif p == "levantar":
    motor.stand_up()
  elif p == "pular_seguro":       # o pulo novo (j), da demonstracao: confere o chao
    if sai_do_chao():
      fila.clear()                # nao pula: levanta e desliga a demonstracao
      fila.append("levantar")
      demo_ligada = False
    else:
      jump_to_head(motor)
  elif p == "inicio":             # volta ao ponto de partida (luminaria em pe)
    motor.trf_all.load_identity()
    motor.turn_head(-motor.head_angle)


def alternar_demo () -> None:
  """Tecla a: liga/desliga a demonstracao automatica."""
  global demo_ligada
  demo_ligada = not demo_ligada


def voltar_ao_inicio () -> None:
  """Tecla 0: cancela o que estava na fila, levanta (se precisar) e
  recoloca a luminaria no ponto de partida."""
  global demo_ligada, resto_cabeca
  demo_ligada = False
  resto_cabeca = 0.0
  fila.clear()
  fila.extend(["levantar", "inicio"])


def planejar_demo () -> None:
  """Demonstracao em loop (tecla a): quando a fila esvazia, confere se o
  proximo pulo cabe no chao. Se couber, enfileira o ciclo dos slides com
  o pulo novo (abaixa, pula na direcao da cabeca, levanta); se nao, para
  e deixa a luminaria em pe."""
  global demo_ligada
  if sai_do_chao():
    demo_ligada = False
    if motor.status == "down":
      fila.append("levantar")
  else:
    fila.extend(["abaixar", "pular_seguro", "levantar"])


# ---------------------------------------------------------------------
# 8. QUADRO, TECLADO E MAIN
# ---------------------------------------------------------------------

def atualizar (dt: float) -> None:
  """Tudo que acontece num quadro, antes de desenhar."""
  mover_camera(dt)
  atualizar_cabeca(dt)
  if motor.curr_anim is None:     # luminaria livre: proximo passo
    if fila:
      executar_passo(fila.pop(0))
    elif demo_ligada:
      planejar_demo()
  atualizar_motor(dt)
  corrigir_deriva()


def draw () -> None:
  global ultimo_t
  agora = time.perf_counter()
  dt = min(agora - ultimo_t, 0.1)
  ultimo_t = agora
  atualizar(dt)
  ms = medidor.quadro()
  if ms is not None:
    canvas.set_title(f"Cena 2 - luminaria e sombra planar (MSAA {MSAA}x) - {ms:.1f} ms/quadro ({1000.0 / ms:.0f} quadros/s)")
  renderer.render(context.get_current_texture(), scene, camera)


ACOES = {
  "q": lambda: canvas.close(),
  "a": alternar_demo,                      # demonstracao automatica
  "0": voltar_ao_inicio,
  "d": lambda: motor.stand_down(),
  "u": lambda: motor.stand_up(),
  "j": lambda: jump_to_head(motor),        # o movimento novo
  "z": lambda: girar_cabeca(-PASSO_CABECA),  # negativo = cabeca vai para a esquerda da tela
  "x": lambda: girar_cabeca(PASSO_CABECA),
  "r": resetar_camera,
  "1": lambda: mover_luz(-0.5),
  "2": lambda: mover_luz(0.5),
}
SETAS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")


def on_key (event: Any) -> None:
  k = event["key"]
  if k in SETAS:
    teclas_camera.add(k)         # enquanto pressionada, a camera se move (ver atualizar)
  elif k in ACOES:
    ACOES[k]()


def on_key_up (event: Any) -> None:
  """Solta a seta: a camera para de se mover."""
  teclas_camera.discard(event["key"])


def main () -> None:
  global canvas, context, renderer, ultimo_t
  canvas = RenderCanvas(size=(900, 650), title=f"Cena 2 - luminaria e sombra planar (MSAA {MSAA}x)",
                        update_mode="continuous", max_fps=60)
  adapter = wgpu.gpu.request_adapter_sync()
  device = adapter.request_device_sync()
  context = canvas.get_context("wgpu")
  target_format = context.get_preferred_format(device.adapter)
  context.configure(device=device, format=target_format)

  renderer = MsaaRenderer(device, target_format, clear_value=(0.85, 0.9, 1.0, 1.0))
  montar_cena(device, target_format, canvas)

  canvas.add_event_handler(on_key, "key_down")
  canvas.add_event_handler(on_key_up, "key_up")
  ultimo_t = time.perf_counter()
  canvas.request_draw(draw)
  loop.run()


if __name__ == "__main__":
  main()