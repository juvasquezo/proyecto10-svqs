// Informe final — Proyecto 10 (replicación de arXiv:2509.06360)
// Compilar:  python -c "import typst; typst.compile('informe/informe.typ', output='informe/informe.pdf', root='.')"
// o subir la carpeta a https://typst.app

#set document(title: "Replicación: simulación variacional en subespacio con cotas de fidelidad")
#set page(paper: "a4", margin: (x: 2cm, y: 2.1cm), numbering: "1")
#set text(lang: "es", size: 10.5pt, font: ("New Computer Modern", "Libertinus Serif", "DejaVu Serif"))
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.")
#set math.equation(numbering: "(1)")
#show figure.caption: set text(size: 9pt)
#set figure(placement: auto)
#set ref(supplement: it => if it.func() == figure { "Fig." } else if it.func() == math.equation { "Ec." } else { it.supplement })
#show heading.where(level: 1): set block(above: 1.2em, below: 0.7em)

#let ket(x) = $lr(|#x chevron.r)$
#let bra(x) = $lr(chevron.l #x|)$

#align(center)[
  #text(15pt, weight: "bold")[Simulación variacional en subespacio con cotas inferiores de fidelidad: replicación y validez de la cota al cambiar el Hamiltoniano]
  #v(0.4em)
  #text(11pt)[NOMBRE DEL ESTUDIANTE] \
  #text(9.5pt)[Computación Cuántica — Proyecto de replicación n.º 10 · diciembre de 2026]
]
#v(0.6em)

#block(inset: (x: 1.2cm))[
  #text(9.5pt)[*Resumen.* Replicamos en simulador el algoritmo de Park _et al._ (arXiv:2509.06360), que entrena un circuito parametrizado poco profundo para reproducir la evolución de Trotter de *todo un subespacio* de estados iniciales, y que certifica el entrenamiento con cotas inferiores de fidelidad (Proposición 1 y una relajación SDP). Reproducimos la Fig. 2 del paper con precisión de tres cifras, los experimentos de 2 qubits (Figs. 4 y 8) y la simulación de 10 qubits (Fig. 7). Encontramos que el éxito del entrenamiento depende fuertemente de la tolerancia de parada del optimizador, mientras que las cotas nunca se violan (0 violaciones en más de 49 000 verificaciones). Como aporte, mostramos que la cota sigue siendo válida para otros cuatro Hamiltonianos, pero que (i) solo garantiza la fidelidad respecto a la evolución de Trotter, no a la exacta, y (ii) deja de ser una garantía si se calcula con fidelidades estimadas con un número finito de disparos; proponemos una corrección de Hoeffding que la restituye.]
]

= Introducción

Simular la dinámica $e^(-i H t)ket(Psi_0)$ es una de las aplicaciones más prometedoras de los computadores cuánticos. El método estándar es la fórmula de Trotter, $e^(-i H t) approx T(delta t)^n$ con $delta t = t\/n$, cuyo problema práctico es que la profundidad del circuito crece linealmente con el tiempo simulado: en hardware ruidoso el resultado se degrada rápidamente. Una alternativa es *comprimir* el circuito de Trotter en un circuito parametrizado (PQC) $U(bold(phi))$ de profundidad fija, entrenado de forma iterativa paso a paso [Berthusen 2022; Lin 2021].

Los métodos iterativos previos entrenan el PQC para *un solo estado inicial*: si se cambia el estado, hay que volver a entrenar. El paper elegido propone entrenar simultáneamente sobre un subespacio $cal(S)$ generado por $d$ estados ortonormales, de modo que un solo entrenamiento sirve para cualquier combinación lineal. Su segundo aporte es una forma de *certificar* el entrenamiento: con las fidelidades que el algoritmo ya mide en cada paso se construye una cota inferior de la fidelidad para cualquier estado del subespacio. Elegí este paper porque combina un algoritmo variacional realista con un resultado teórico verificable numéricamente, y porque la pregunta del aporte —¿sigue siendo válida la cota al cambiar el Hamiltoniano?— obliga a entender qué garantiza exactamente la cota y qué no.

= Modelo y métodos

*Hamiltoniano.* Se usa el modelo de Ising con campo transversal y longitudinal (Ec. 13 del paper)
$ H = -J sum_(j=1)^(N-1) X_j X_(j+1) - g sum_(j=1)^N Z_j - h sum_(j=1)^N X_j, $
con $J = g = h = 1$, tiempo total $t = 1$ y $n = 10$ pasos ($delta t = 0.1$). Del código publicado por los autores tomamos el paso de Trotter de segundo orden $T(delta t) = e^(i g delta t/2 sum Z) e^(i delta t sum X X) e^(i h delta t sum X) e^(i g delta t/2 sum Z)$.

*Algoritmo.* Dados $d$ estados base ${ket(Psi_i)}$ y las $d-1$ superposiciones $ket(Psi_i^+) = (ket(Psi_0) + ket(Psi_i))\/sqrt(2)$, en el paso $m$ se minimiza (Ec. 3 del paper)
$ C_m (bold(phi)_m) = 1 - 1/(2d-1) (sum_(i=0)^(d-1) |bra(Psi_i (bold(phi)_m)) T(delta t) ket(Psi_i (overline(bold(phi))_(m-1)))|^2 + sum_(i=1)^(d-1) |bra(Psi_i^+ (bold(phi)_m)) T(delta t) ket(Psi_i^+ (overline(bold(phi))_(m-1)))|^2), $ <eq:cost>
donde $overline(bold(phi))_(m-1)$ es el óptimo del paso anterior y $U(overline(bold(phi))_0) = I$. El primer término hace que cada estado base evolucione bien; el segundo es indispensable porque la fidelidad es insensible a las *fases relativas* entre estados base: sin él, el PQC puede reproducir $ket(00)$ y $ket(11)$ pero no sus superposiciones (Sec. 3.3). Las fidelidades se miden con el circuito de la Fig. 1 del paper: se prepara $ket(Psi_i)$, se aplica $U^dagger (overline(bold(phi))_(m-1))$, $T(delta t)$ y $U(bold(phi)_m)$, se deshace la preparación y se mide la probabilidad de $ket(0 dots 0)$.

*Cota de la Proposición 1.* Como el ángulo $Theta = arccos|chevron.l psi|psi' chevron.r|$ cumple la desigualdad triangular, la fidelidad del estado entrenado con la evolución de Trotter completa satisface
$ F_i (m) = |bra(Psi_i (overline(bold(phi))_m)) T(delta t)^m ket(Psi_i)|^2 >= cos^2 (min[sum_(j=1)^m arccos sqrt(f_(i,j)), pi/2]), $ <eq:prop1>
donde $f_(i,j)$ es la fidelidad de un solo paso obtenida en el entrenamiento. La cota es "gratis": no requiere ejecutar $T^m$.

*Cota SDP (Teorema 1).* Para un estado arbitrario $ket(Psi) = sum_i c_i ket(Psi_i)$, la peor fidelidad compatible con las cotas de los $2d-1$ estados de entrenamiento es un QCQP no convexo (NP-difícil). Definiendo $f_(k q) = chevron.l Phi_k|Psi_q chevron.r$ y $F = bold(f) bold(f)^dagger in CC^(d^2 times d^2)$ y eliminando la restricción de rango, se obtiene el SDP
$ min_(F succ.eq 0) "Tr"[M(bold(c)) F] quad "s.a." quad L_s <= "Tr"[M(bold(a)_s) F] <= 1, quad sum_k F_(k gamma, k gamma) <= 1, $ <eq:sdp>
con $M(bold(a)) = overline(bold(w)) bold(w)^T$, $bold(w) = overline(bold(a)) times.o bold(a)$, y $L_s$ la cota de la @eq:prop1 para cada estado de entrenamiento $bold(a)_s$. Su valor óptimo es una cota inferior válida para *cualquier* estado del subespacio.

*Implementación.* Escribí un simulador de vector de estado en JAX (paquete `svqs/`, unas 650 líneas); el SDP se resuelve con CVXPY + Clarabel. Los ansatz son los de la Fig. 3 del paper: SU(4) (15 parámetros, universal para 2 qubits) y ZXZ+CNOT (12 parámetros); para 10 qubits, una escalera de 9 bloques SU(4) por capa (135 parámetros por capa). Para 2 qubits uso, como los autores, la optimización mínima secuencial (NFT): cada parámetro se fija en el máximo exacto de la sinusoide que describe el costo, usando 3 evaluaciones, hasta que el costo cambia menos que una tolerancia entre barridos. Para 10 qubits uso SGD de Optax con tasa de aprendizaje 0.1. Verifiqué que los parámetros iniciales dan la identidad ($|"Tr" U|\/4 = 1$ a precisión de máquina) y que mi bloque $X X$ coincide con la descomposición en CNOT de los autores. Para cada entrenamiento evalúo 500 estados aleatorios (Haar) del subespacio y, para 200 de ellos, la cota SDP en cada paso. Todo corre con semilla fija (`1234`) con `bash run_all.sh`.

= Replicación

== Fig. 2: cota SDP

#figure(image("../figures/fig2_sdp.png", width: 82%),
  caption: [Cota SDP para $cos(theta\/2)ket(Psi_0) + e^(i phi) sin(theta\/2)ket(Psi_1)$. (a) Restricciones $F_0 = F_1 = F_1^+ = 0.99$; (b) agregando $F_1^- = 0.99$; (c) y (d) en función de la infidelidad $epsilon$ para $theta = pi\/2$. Coincide con la Fig. 2 del paper.]) <fig2>

La @fig2 reproduce la Fig. 2 del paper. Los valores coinciden con los leídos de la figura original en tres cifras (Tabla 1). Dos observaciones: la cota es peor para el estado "opuesto" a $ket(Psi_1^+)$ ($phi = pi$), y agregar la restricción $F_1^-$ la levanta para *todos* los estados. Además, cerca de $epsilon = 0$ la cota cae como $1 - c sqrt(epsilon)$ (por ejemplo, $0.96$ para $epsilon = 10^(-4)$ y $phi = pi$), mucho más rápido que la infidelidad de los estados de entrenamiento. Esto será importante en la Sec. 3.2.

== Fig. 4: Ising de 2 qubits

Subespacio ${ket(00), ket(11)}$, estados de entrenamiento $ket(00), ket(11), ket(+) = (ket(00) + ket(11))\/sqrt(2)$. El paper entrenó en el procesador `ibm_yonsei` (50 000 disparos, tolerancia $10^(-3)$). Como no tengo acceso a ese hardware, corrí cinco escenarios: simulación ideal con tolerancias $10^(-3)$, $10^(-4)$ y $10^(-6)$; 50 000 disparos; y 50 000 disparos más un canal despolarizante de 2 qubits con $p = 1%$ por CNOT (un modelo sencillo del ruido del procesador Eagle).

#figure(image("../figures/fig4_2q.png", width: 88%),
  caption: [Fidelidad con la evolución de Trotter de los tres estados de entrenamiento (líneas sólidas), su cota de la Proposición 1 (punteadas) y 500 estados aleatorios del subespacio (amarillo). Arriba: simulación ideal, tolerancia $10^(-4)$. Abajo: 50 000 disparos y ruido despolarizante de 1 %, tolerancia $10^(-3)$ (como en el experimento).]) <fig4>

La @fig4 reproduce cualitativamente la Fig. 4 del paper: los PQC capturan la dinámica de los tres estados, los estados aleatorios quedan en la misma franja, la cota es siempre menor que la fidelidad real y SU(4) es mejor que ZXZ+CNOT. Cuantitativamente, la fidelidad mínima depende mucho de cuándo se detiene el optimizador (Tabla 1): con la tolerancia del paper ($10^(-3)$) obtengo 0.881 (SU(4)) y 0.780 (ZXZ), *por debajo* de lo reportado en hardware (> 0.94 y > 0.86). Con $10^(-4)$, SU(4) llega a 0.955 y, con $10^(-6)$, a 0.9999. La explicación más probable es que en hardware el ruido estadístico y la deriva del dispositivo hacen que el criterio "el costo cambió menos de $10^(-3)$" tarde más en cumplirse, así que el optimizador da más barridos de los que da un simulador ideal. Para ZXZ+CNOT la limitación es de expresividad: aun con $10^(-6)$ la fidelidad mínima es 0.870, consistente con el 0.86 del paper.

*Verificación de las cotas.* En los 10 entrenamientos (5 escenarios × 2 ansatz) comprobé la Proposición 1 en todos los pasos y estados (330 casos) y la cota SDP para 200 estados aleatorios en cada paso (22 000 casos): *0 violaciones*, con una diferencia máxima de $10^(-15)$, es decir, error de redondeo. La cota SDP es, sin embargo, muy conservadora: en $t = 1$ y con tolerancia $10^(-4)$, su mínimo sobre los estados aleatorios es 0.21 (SU(4)), mientras que la fidelidad real mínima es 0.93. Solo con un entrenamiento casi perfecto ($10^(-6)$) la cota SDP se vuelve informativa (0.94). Esto es consecuencia directa del comportamiento $sqrt(epsilon)$ de la @fig2.

== Fig. 8: ¿hacen falta los estados $ket(Psi_i^+)$?

#figure(image("../figures/fig8_ablation.png", width: 90%),
  caption: [Entrenamiento con menos estados (tolerancia $10^(-4)$, 50 000 disparos como en la simulación de los autores). Sin $ket(+)$ los estados entrenados se reproducen, pero las superposiciones no.]) <fig8>

Sin el estado $ket(+)$, el PQC reproduce los estados de entrenamiento pero la fase relativa entre $ket(00)$ y $ket(11)$ queda libre: la fidelidad de $ket(+)$ en $t = 1$ cae a 0.11 (SU(4)) y la de los estados aleatorios, hasta 0.11 (@fig8), como en la Fig. 8 del paper. Un detalle que no está en el texto del paper: en simulación ideal (sin disparos) la fase relativa casi no se mueve, porque es una dirección plana del costo y el optimizador no tiene motivo para recorrerla; con SU(4) y ${ket(00), ket(11)}$ obtuve $F(ket(+)) = 0.996$. Es el *ruido estadístico* el que hace derivar la fase. Por eso usé 50 000 disparos, como en el notebook de los autores.

== Fig. 7: Ising de 10 qubits

#figure(image("../figures/fig7_10q.png", width: 92%),
  caption: [10 qubits, subespacio ${ket(0 dots 0), ket(1 dots 1)}$, ansatz en escalera de bloques SU(4) con (a) una y (b) dos capas, SGD con lr = 0.1.]) <fig7>

Con una capa (135 parámetros) la fidelidad mínima de los tres estados en $t = 1$ es 0.759, frente a $approx 0.78$ en el paper; con dos capas (270 parámetros) es 0.989, frente a $> 0.99$ ("error menor al 1 %"). Los 500 estados aleatorios siguen de cerca a los tres representativos (mínimos de 0.759 y 0.988), lo que confirma que el entrenamiento sobre $2d - 1 = 3$ estados generaliza a todo el subespacio también con 10 qubits (@fig7). Las cotas no se violan en ningún caso (33 + 2200 verificaciones por configuración); la cota de la Proposición 1 en $t = 1$ es 0.63 con una capa y 0.96 con dos. Un detalle práctico que el paper no menciona: SGD con lr = 0.1 converge lentamente, sobre todo para el estado GHZ (su fase relativa gira $2 N g delta t = 2$ rad por paso). Con 2000 iteraciones por paso temporal obtuve solo 0.65 con una capa; para acercarme a los valores del paper necesité hasta 20 000 iteraciones por paso (implementadas con `jax.lax.scan`).

#figure(
  text(8.5pt)[#table(columns: (auto, 1fr, auto, auto), align: (left, left, center, center), inset: 3.5pt,
    table.header([*Fig.*], [*Cantidad*], [*Paper*], [*Este trabajo*]),

    [2(a)], [Mín. cota SDP, $phi = pi\/4, pi\/2, pi$], [≈ 0.85, 0.73, 0.63], [0.844, 0.729, 0.632],
    [2(b)], [Mín. cota con $F_1^-$, $phi = pi\/2$], [≈ 0.80], [0.801],
    [2(c)], [Cota en $epsilon = 0.1$, $phi = 0, pi\/4, pi\/2, pi$], [≈ 0.90, 0.50, 0.25, 0.10], [0.900, 0.499, 0.250, 0.100],
    [2(d)], [Cota en $epsilon = 0.1$ con $F_1^-$, $phi = pi\/2$], [≈ 0.40], [0.400],
    [4], [SU(4): mín. fidelidad 3 estados, tol $10^(-3)$ / $10^(-4)$ / $10^(-6)$], [> 0.94 (hardware)], [0.881 / 0.955 / 0.9999],
    [4], [SU(4): ídem con 50k disparos + ruido 1 %], [> 0.94 (hardware)], [0.891],
    [4], [ZXZ+CNOT: mín. fidelidad, tol $10^(-3)$ / $10^(-4)$ / $10^(-6)$], [> 0.86 (hardware)], [0.780 / 0.774 / 0.870],
    [4], [Mín. 500 estados aleatorios en $t=1$ (tol $10^(-4)$), SU(4) / ZXZ], [≈ estados repr.], [0.930 / 0.766],
    [4], [Viol. Prop. 1 / SDP (10 entrenamientos)], [0], [0 de 330 / 0 de 22 000],
    [8], [$F(ket(+))$ en $t = 1$ entrenando solo con $ket(00), ket(11)$: SU(4) / ZXZ], [≈ 0.25 / ≈ 0.4], [0.111 / 0.717],
    [7], [10 qubits, 1 capa: mín. fidelidad en $t = 1$], [≈ 0.78], [0.759],
    [7], [10 qubits, 2 capas: mín. fidelidad en $t = 1$], [> 0.99], [0.989],
    [7], [Viol. Prop. 1 / SDP (2 entrenamientos)], [0], [0 de 66 / 0 de 4400],
  )],
  caption: [Tabla de replicación. Los valores del paper marcados con ≈ se leyeron de sus figuras. "Viol." = número de casos en que la fidelidad real quedó por debajo de la cota.]) <tab1>

= Aporte propio: ¿sigue siendo válida la cota al cambiar el Hamiltoniano?

La Proposición 1 y el Teorema 1 son desigualdades matemáticas que no dependen del Hamiltoniano. Por eso la pregunta interesante no es si "se cumplen" en abstracto, sino *qué garantizan* cuando se usan en la práctica. Estudié tres aspectos con 2 qubits, $t = 1$, $delta t = 0.1$ y tolerancia $10^(-4)$.

*A. Otros Hamiltonianos.* Además del caso del paper, entrené con: TFIM crítico ($g = 1$, $h = 0$), TFIM de campo fuerte ($g = h = 3$), una cadena XYZ con campos ($J_x, J_y, J_z = 1, 0.7, 0.4$; $h_x = 0.5$, $h_z = 0.3$) y una cadena XXX con campo en $X$. Resultado (@figA): *0 violaciones* de la Proposición 1 (330 casos) y de la cota SDP (22 000 casos) en los 10 entrenamientos. Lo que sí cambia con el Hamiltoniano es *qué tan útil* es la cota. Cuando la dinámica dentro del subespacio es simple (TFIM crítico, XXX: el subespacio de paridad par es invariante y fácil de aprender), la fidelidad es $> 0.998$ y la cota de la Proposición 1 es casi exacta (brecha $< 10^(-3)$). En los casos que acoplan fuertemente $ket(00)$ y $ket(11)$ (TFIM del paper, campo fuerte), la cota SDP mínima cae hasta 0.2 o menos, aunque la fidelidad real siga por encima de 0.9.

#figure(image("../figures/aporte_hamiltonianos.png", width: 100%),
  caption: [Aporte A y B. Para cada Hamiltoniano y ansatz: fidelidad real con la evolución de Trotter (sólido), cota de la Proposición 1 (punteado), fidelidad con la evolución *exacta* (×), mínimo de 500 estados aleatorios y mínimo de la cota SDP.]) <figA>

*B. Trotter frente a la evolución exacta.* La cota certifica la fidelidad respecto a $T(delta t)^m ket(Psi)$, no respecto a $e^(-i H m delta t) ket(Psi)$. Si uno la interpreta (como sería natural) como una garantía sobre la *dinámica física*, puede fallar: con $g = h = 3$ la fidelidad con la evolución exacta cae por debajo de la cota en 7 de 33 casos con SU(4) y 4 con ZXZ (violación máxima 0.0024), y en el caso XYZ en 14 y 7 casos (violación máxima $2 times 10^(-4)$); incluso en el TFIM del paper hay 2 violaciones de tamaño $10^(-5)$. La violación es del orden del error de Trotter, que crece con $||H|| delta t$. Para que la cota hable de la dinámica real hay que sumarle una cota del error de Trotter (por ejemplo con el ángulo $arccos sqrt(F_"Trotter")$ en la misma desigualdad triangular).

*C. Fidelidades estimadas con disparos.* En un experimento las $f_(i,j)$ no se conocen exactamente: se estiman con $S$ disparos. Si se insertan las estimaciones directamente en la @eq:prop1, la "cota" ya no es una garantía (@figC). Con 200 repeticiones del muestreo, la probabilidad de que falle en algún paso o estado es del 90–100 % para todos los Hamiltonianos, incluso con $S = 10^5$. El tamaño de la violación escala como $1\/sqrt(S)$ y es pequeño (≈ 0.04 con $S = 100$ y ≈ $10^(-4)$ con $S = 10^5$ en el TFIM del paper), pero la cota SDP hereda el problema: con $S = 100$ falla para algún estado aleatorio en el 40–100 % de las repeticiones, según el Hamiltoniano. En mis corridas con disparos de la Sec. 3.2 aparecieron 2–3 violaciones de la Proposición 1 de tamaño $tilde 10^(-4)$. Curiosamente, *el ruido de compuertas ayuda*: el ruido despolarizante solo baja las fidelidades medidas, y con ruido de 1 % no hubo ninguna violación.

#figure(image("../figures/aporte_disparos.png", width: 100%),
  caption: [Aporte C (SU(4), 200 repeticiones del muestreo). (a) Probabilidad de que la cota calculada con fidelidades estimadas falle; (b) tamaño promedio de la violación máxima frente a $1\/sqrt(S)$; (c) con la corrección de Hoeffding no hay violaciones.]) <figC>

*Corrección propuesta.* Reemplazar cada estimación por una cota inferior de confianza de Hoeffding, $f_(i,j) arrow.r hat(f)_(i,j) - sqrt(ln(K\/delta)\/(2S))$, donde $K$ es el número de fidelidades estimadas. Por la cota de la unión, con probabilidad $>= 1 - delta$ todas las $f$ corregidas son menores que las reales; como la @eq:prop1 y el SDP son monótonos en esas cantidades, la cota resultante es válida con probabilidad $>= 1 - delta$. Con $delta = 0.05$ obtuve *0 violaciones* en todos los Hamiltonianos y todos los $S$ (@figC c). El costo es que la cota se afloja en $tilde sqrt(ln(K\/delta)\/S)$ por paso, así que con pocos disparos se vuelve trivial.

= Discusión

*Discrepancias.* (i) Con la tolerancia del paper obtengo fidelidades menores que las del hardware; atribuyo la diferencia al criterio de parada, no al algoritmo, porque con tolerancias menores supero los valores reportados. El paper no dice cuántos barridos hizo su optimizador; ese dato es necesario para una replicación exacta. (ii) En la Fig. 8 la deriva de la fase solo aparece con ruido de disparos. (iii) Para 10 qubits el paper no reporta el número de pasos de SGD, y con lr = 0.1 la convergencia es lenta, sobre todo para el estado GHZ, que acumula una fase relativa de $2 N g delta t$ por paso.

*Limitaciones del simulador y del método.* No modelé el ruido real del procesador (relajación, errores de lectura, conectividad); mi modelo de ruido es un despolarizante global por compuerta de 2 qubits y solo para $N = 2$. Como en el paper, evalué la fidelidad final con simulación exacta de los parámetros entrenados. Sobre el método: la cota SDP es poco informativa salvo que el entrenamiento sea casi perfecto ($1 - c sqrt(epsilon)$), y, aunque es polinomial, su costo crece como $O(d^7)$ (Teorema 1 del paper; la variable es una matriz $d^2 times d^2$), así que en la práctica solo sirve para subespacios pequeños.

= Conclusiones

Logré replicar los resultados principales del paper: la Fig. 2 numéricamente exacta, y las Figs. 4, 7 y 8 cualitativamente, con diferencias que pude rastrear a detalles del entrenamiento que el paper no especifica. Aprendí que en un algoritmo variacional los "detalles" de la optimización (tolerancia, número de pasos, ruido estadístico) pesan tanto como la arquitectura, y que una cota de rendimiento es valiosa precisamente porque no depende de ellos: en todas mis corridas la cota se cumplió. Respecto a la pregunta del aporte: *la cota sigue siendo válida para cualquier Hamiltoniano*, pero hay que leerla bien: garantiza fidelidad con la evolución de *Trotter* y solo si las fidelidades por paso se conocen exactamente. Con datos experimentales debe usarse una versión estadísticamente corregida, como la de Hoeffding propuesta aquí. Si repitiera el proyecto, probaría la corrección en hardware real y añadiría la cota del error de Trotter para obtener una garantía sobre la dinámica física.

= Referencias

#set par(justify: false)
#text(9pt)[
+ S. Park, D. Lee, J. Bang, H. Ryu, K. Baek, "Subspace Variational Quantum Simulation: Fidelity Lower Bounds as Measures of Training Success", arXiv:2509.06360v5 (2026). Código: github.com/sPark9144/svqs-fid-lb.
+ K. M. Nakanishi, K. Fujii, S. Todo, "Sequential minimal optimization for quantum-classical hybrid algorithms", Phys. Rev. Research 2, 043158 (2020).
+ N. F. Berthusen _et al._, Phys. Rev. Research 4, 023097 (2022); S.-H. Lin _et al._, PRX Quantum 2, 010342 (2021).
+ M. A. Nielsen, I. L. Chuang, _Quantum Computation and Quantum Information_, Cambridge (2010).
+ W. Hoeffding, "Probability inequalities for sums of bounded random variables", J. Am. Stat. Assoc. 58, 13 (1963).
+ Herramientas: JAX, Optax (DeepMind, 2020), CVXPY (Diamond y Boyd, 2016) con Clarabel, NumPy, Matplotlib, Typst.
]
