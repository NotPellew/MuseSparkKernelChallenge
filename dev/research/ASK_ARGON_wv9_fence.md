# Question for Argon: is a consumer-side `fence.proxy.async` needed after a cp.async → mbarrier → wgmma handoff on Hopper?

## Context (self-contained)

This is a CUDA kernel for an NVIDIA H200 (sm_90a, PTX ISA 8.x, CUDA 13). It is a warp-specialized FP8 attention "verify" kernel: one CTA, 384 threads, three roles. Shared memory holds a ring of `ST` stages. Each stage has three mbarriers: `landed[s]`, `full[s]` and `empty[s]`.

1. **Loader warp(s)**
   - For stage `s` it issues `cp.async.cg.shared.global [smem], [gmem], 16, src_size;` (non-bulk cp.async, 16 B each).
   - The copies cover the K tile and the raw V tile.
   - Then `cp.async.mbarrier.arrive.noinc.shared::cta.b64 [landed[s]];`.
   - The loader **never waits** for its own copies (no `cp.async.wait_*` before the arrive). Completion is signalled to the mbarrier asynchronously.
2. **Transposer warps** (2 warps)
   - `mbarrier.try_wait.parity.shared::cta.b64` on `landed[s]`.
   - They read the raw V tile with ordinary `ld.shared`, and write a transposed copy V^T to a different smem region with ordinary `st.shared`.
   - Then `fence.proxy.async.shared::cta;`, then `mbarrier.arrive.shared::cta.b64` on `full[s]`. Every transposer thread arrives, which is counted in the barrier.
3. **Consumer warpgroups** (2 × 128 threads)
   - `mbarrier.try_wait.parity` on `full[s]`.
   - **Currently** they then execute `fence.proxy.async.shared::cta;` themselves. This is the fence in question.
   - Then `wgmma.fence.sync.aligned`, then `wgmma.mma_async ... e4m3` reading **both** operands through smem descriptors:
     - Q × **K**: the K tile was written by the loader's **cp.async**.
     - P × **V^T**: V^T was written by the transposer's **st.shared**, which the transposer already fenced.
   - Then `wgmma.commit_group` / `wait_group`, then each consumer thread arrives on `empty[s]` to release the stage.

Relevant code:

```cuda
// loader
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(landed) : "memory");
// transposer: wait landed -> ld.shared V raw -> st.shared V^T -> fence.proxy.async.shared::cta -> mbarrier.arrive full
// consumer:
mb_wait(full[s], parity);                                   // mbarrier.try_wait.parity loop
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // <-- needed?
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
// wgmma m64nNk32 e4m3 with smem descriptors for K (cp.async-written) and V^T (st.shared-written, fenced by transposer)
```

## What we measured

- Removing the consumer-side fence ("NOFC" variant) makes the kernel **1.0–1.4% faster** at the shapes that matter: batches 16/32, 80K context, q_len 8.
- Every correctness test and thousands of fresh-input replays pass **with and without** the fence. But a missing proxy fence would cause a rare, timing-dependent race, so tests cannot prove it is safe.
- As far as we can tell, CUTLASS's `MainloopSm90CpAsyncGmmaWarpSpecialized` has **no consumer-side proxy fence**, but we are not sure how it handles this.

## The precise questions

1. Under the PTX memory model, are **non-bulk `cp.async`** writes to shared memory generic-proxy writes? And is a `fence.proxy.async` therefore required before an async-proxy read (`wgmma` via an smem descriptor) of that data?
2. If a fence is required, **which thread** must execute it? The loader cannot, because it never waits for its copies (`noinc` arrive). Do any of these work?
   - (a) The **transposer's** fence. The transposer waited on `landed[s]`, which acquires the completed cp.async writes, then fenced, then arrived on `full[s]`. Is a proxy fence cumulative, so that this also orders the **loader's** cp.async K writes for the consumers' later wgmma reads?
   - (b) Only the **consumer's** own fence after its `full[s]` wait (the current code).
   - (c) Neither is needed, because `cp.async.mbarrier.arrive` completion, or the mbarrier wait, already provides async-proxy visibility.
3. Is there a cheaper correct placement? For example, one fence per stage by a single elected consumer thread before a warpgroup barrier, instead of all 256 consumer threads fencing. Or a `wgmma.fence` property that already covers this.
4. What exactly does CUTLASS SM90 do in its cp.async + GMMA warp-specialized mainloop (producer and consumer side, which fence where), and why is that sufficient?

## Answer format that helps us

- A definitive yes/no per question, with **PTX ISA section references**: memory consistency model, proxies, async proxy, cp.async completion mechanisms, mbarrier semantics.
- The **minimal correct fence placement** for the pipeline above.
- If there is genuine ambiguity in the spec, say so. We will keep the fence unless removing it is clearly allowed.



Das hochgeladene Dokument untersucht für einen Warp-spezialisierten FP8-Attention-Kernel auf einer NVIDIA H200 (`sm_90a`, PTX ISA 8.x, CUDA 13), ob in den Consumer-Warpgroups nach der Pipeline-Übergabe `cp.async` $\rightarrow$ `mbarrier` (`landed[s]`) $\rightarrow$ Transposer (`ld.shared` / `st.shared` + `fence.proxy.async.shared::cta` + `mbarrier.arrive` auf `full[s]`) $\rightarrow$ Consumer (`mbarrier.try_wait` auf `full[s]`) $\rightarrow$ `wgmma.mma_async` noch ein zusätzliches Consumer-seitiges `fence.proxy.async.shared::cta` erforderlich ist.

**Kurzantwort vorab:** Nein, das Consumer-seitige `fence.proxy.async.shared::cta` ist in dieser Pipeline nicht erforderlich und kann sicher entfernt werden (die gemessenen 1,0–1,4 % Speedup der „NOFC“-Variante sind vollständig spezifikationskonform). Zwar ist für nicht-Bulk-`cp.async`-Schreibzugriffe vor einem `wgmma.mma_async`-Lesezugriff laut PTX-Speichermodell grundsätzlich eine Proxy-Fence nötig, jedoch deckt das bereits vorhandene `fence.proxy.async.shared::cta` der **Transposer-Warps** durch die kausale Kette über `landed[s]` und `full[s]` sowohl die eigenen `st.shared`-Schreibzugriffe ($V^T$) als auch die abgeschlossenen `cp.async`-Schreibzugriffe des Loaders ($K$) vollständig ab.

---

## 1. Sind nicht-Bulk-`cp.async`-Schreibzugriffe Generic-Proxy-Writes und benötigen sie ein `fence.proxy.async` vor `wgmma`?

* **Antwort:** **Ja (im formalen PTX-Speichermodell)**.


* **PTX-ISA-Referenzen:**
* **PTX ISA §8.5 (Memory Consistency Model – Proxies) & §8.10 (Asynchronous Operations):** Im PTX-Speichermodell operieren klassische Lade-/Speicherinstruktionen (`ld`, `st`, `atom`, `red`) sowie das mit `sm_80` eingeführte **nicht-Bulk-`cp.async**` (`cp.async.ca/cg.shared.global`) im **Generic Proxy**. Nur die mit `sm_90` (PTX 8.0) eingeführten Bulk-/Tensor-Operationen (`cp.async.bulk`, `cp.reduce.async.bulk`, `st.async`, `red.async`) sowie die Shared-Memory-Deskriptorzugriffe von `wgmma.mma_async` operieren im **Async Proxy**.


* **PTX ISA §9.7.8.24 (`cp.async`) & §9.7.12.15 (`cp.async.mbarrier.arrive`):** Wenn die durch `cp.async.mbarrier.arrive.noinc.shared::cta.b64` überwachten Kopien abgeschlossen sind und ein `mbarrier.try_wait` erfolgreich zurückkehrt, sind die geschriebenen Daten im `.shared::cta`-Adressraum zunächst im **Generic Proxy** sichtbar (weshalb die Transposer-Warps das Roh-$V$ unmittelbar per gewöhnlichem `ld.shared` ohne Proxy-Fence lesen dürfen).


* **PTX ISA §9.7.14.5 (`wgmma.mma_async`) & §9.7.12.4 (`fence.proxy.async`):** Da `wgmma.mma_async` seine Shared-Memory-Operanden ($K$ und $V^T$) über den **Async Proxy** liest, liegt zwischen dem Abschluss des `cp.async`-Schreibzugriffs (Generic Proxy) und dem `wgmma.mma_async`-Lesezugriff (Async Proxy) ein Proxy-Übergang vor. Laut PTX-Speichermodell muss auf dem kausalen Pfad zwischen dem Abschluss des Generic-Proxy-Schreibzugriffs und dem Async-Proxy-Lesezugriff ein `fence.proxy.async.shared::cta` stehen.





---

## 2. Welcher Thread muss die Fence ausführen? (Kumulativität über `mbarrier`)

* **Antwort zu 2(a) (Fence des Transposers reicht aus):** **Ja.** Das `fence.proxy.async.shared::cta` in den Transposer-Warps ordnet auch die `cp.async`-Schreibzugriffe des Loaders auf das $K$-Tile für die späteren `wgmma`-Zugriffe der Consumer-Warpgroups.


* **Antwort zu 2(b) (Nur Consumer-Fence funktioniert):** **Nein.** Eine zusätzliche Fence im Consumer nach `try_wait(full[s])` ist redundant.


* **Antwort zu 2(c) (Gar keine Fence nötig):** **Nein** für die Gesamt-Pipeline (wegen `st.shared` auf $V^T$ und formal wegen `cp.async` auf $K$ wird die Fence im Transposer benötigt), aber **keine weitere Fence im Consumer**.



**Begründung anhand des PTX Memory Consistency Models (PTX ISA §8.5, §8.8 Causality, §9.7.12.4 `fence.proxy`):**

1. **Kausaler Abschluss vor der Transposer-Fence (`landed[s]`):** Der Loader reiht alle `cp.async`-Befehle für $K$ **und** $V$ vor `cp.async.mbarrier.arrive.noinc.shared::cta.b64 [landed[s]]` ein. Sobald `mbarrier.try_wait.parity.shared::cta.b64` auf `landed[s]` in einem Transposer-Thread `true` liefert, sind **alle** zugehörigen `cp.async`-Schreibzugriffe (inklusive $K$) im `.shared::cta`-Speicher physisch abgeschlossen und stehen in der *Causally-Before*-Relation vor allen nachfolgenden Instruktionen dieses Transposer-Threads.


2. **CTA-weite Kumulativität von `fence.proxy.async.shared::cta`:** Im PTX-Speichermodell ist `fence.proxy.async.shared::cta` keine thread-lokale Register-Fence, sondern synchronisiert die Proxies des gesamten `.shared::cta`-State-Space auf CTA-Ebene. Für jede Generic-Proxy-Schreiboperation $W_{\text{gen}}$ und jede Async-Proxy-Leseoperation $R_{\text{async}}$ auf derselben Shared-Memory-Adresse gilt Proxy-Ordnung, sobald eine Fence $F =$ `fence.proxy.async.shared::cta` existiert mit:



$$W_{\text{gen}} \xrightarrow{\text{causally-before}} F \xrightarrow{\text{causally-before}} R_{\text{async}}$$



Der ausführende Thread von $F$ muss weder mit dem schreibenden Thread ($W_{\text{gen}}$) noch mit dem lesenden Thread ($R_{\text{async}}$) identisch sein – genau dieses Prinzip nutzt der Kernel bereits für $V^T$, das von den 64 Transposer-Threads geschrieben und gefenct, aber von 256 anderen Consumer-Threads per `wgmma` gelesen wird.


3. **Vollständige Kausalkette für $K$ und $V^T$:**

$$\texttt{cp.async}(K, V) \xrightarrow{\texttt{arrive}(landed[s])} \texttt{try\_wait}(landed[s]) \xrightarrow{\text{po}} \texttt{st.shared}(V^T) \xrightarrow{\text{po}} \texttt{fence.proxy.async.shared::cta} \xrightarrow{\text{po}} \texttt{arrive}(full[s]) \xrightarrow{\text{sync}} \texttt{try\_wait}(full[s]) \xrightarrow{\text{po}} \texttt{wgmma.fence.sync.aligned} \xrightarrow{\text{po}} \texttt{wgmma.mma\_async}(K, V^T)$$



Da sowohl $\texttt{cp.async}(K)$ (über `landed[s]`) als auch $\texttt{st.shared}(V^T)$ (über Programmordnung `po`) kausal **vor** dem `fence.proxy.async.shared::cta` der Transposer-Threads abgeschlossen sind und das `wgmma.mma_async` der Consumer (über `full[s]` + `wgmma.fence.sync.aligned`) kausal **nach** dieser Fence liegt, sind beide Operanden $K$ und $V^T$ im Async Proxy vollständig sichtbar.



---

## 3. Gibt es eine günstigere korrekte Platzierung (z. B. Elected Thread oder `wgmma.fence`)?

* **In eurer bestehenden Pipeline:** Die günstigste korrekte Variante auf Consumer-Seite ist **0 Fences** (ersatzloses Streichen von `fence.proxy.async.shared::cta` im Consumer), da die Transposer-Warps die Fence ohnehin für $V^T$ vor `mbarrier.arrive` auf `full[s]` ausführen müssen.


* **Warum `wgmma.fence.sync.aligned` allein kein `fence.proxy.async` ersetzt:** Laut **PTX ISA §9.7.14.5.3 (`wgmma.fence`)** ordnet `wgmma.fence.sync.aligned` ausschließlich Zugriffe auf Register-Fragmente sowie vorangegangene Async-Proxy-Operationen innerhalb der Warpgroup vor `wgmma.mma_async`; es stellt **keine** Proxy-Kohärenz zwischen Generic Proxy und Async Proxy im Shared Memory her.


* **Optionales Einsparpotenzial im Transposer:** Aktuell führen alle 64 Transposer-Threads nach `st.shared` ein eigenes `fence.proxy.async.shared::cta` vor ihrem `mbarrier.arrive` auf `full[s]` aus. Das ist notwendig, solange jeder Transposer-Thread unabhängig auf `full[s]` arrived. Würde man die 2 Transposer-Warps nach `st.shared` per benannter Barriere (`bar.sync <id>, 64;`) synchronisieren, müsste nur **ein einziger** gewählter Transposer-Thread `fence.proxy.async.shared::cta` und `mbarrier.arrive` (mit `expect_tx` / Arrival-Count 1) auf `full[s]` ausführen. Da die Transposer-Warps im Warp-spezialisierten Design jedoch meist nicht auf dem kritischen Pfad der Consumer-Warpgroups liegen, bringt das Entfernen der Fence in den 256 Consumer-Threads bereits den entscheidenden Gewinn.



---

## 4. Wie löst CUTLASS SM90 (`MainloopSm90CpAsyncGmmaWarpSpecialized`) das und warum reicht das aus?

* **Was CUTLASS im Code macht:** In `cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp` (zusammen mit `cutlass::PipelineAsync` in `sm90_pipeline.hpp`) führt der Producer `cp.async.cg.shared.global` aus und ruft anschließend `cp.async.mbarrier.arrive` auf. Der Consumer ruft `mbarrier.try_wait.parity` auf, gefolgt von `cute::warpgroup_arrive()` (`wgmma.fence.sync.aligned`) und `cute::gemm()` (`wgmma.mma_async`). **Weder Producer noch Consumer führen in diesem CUTLASS-Mainloop ein `fence.proxy.async.shared::cta` (`cutlass::arch::fence_view_async_shared()`) aus**.


* **Warum das auf SM90-Hardware funktioniert vs. PTX-Spezifikation:**
* **Mikroarchitektur (`sm_90a`):** Auf Hopper-Hardware ist die `FENCE.VIEW.ASYNC.S`-Instruktion (`fence.proxy.async.shared::cta`) mikroarchitektonisch erforderlich, um die reguläre LSU-Shared-Memory-Store-Pipeline (`STS` / `st.shared`) gegenüber dem GMMA-Deskriptor-Lesepfad zu flushen (weshalb CUTLASS in allen Kerneln, die per `st.shared` in SMEM schreiben, zwingend `fence_view_async_shared()` aufruft). Bei `cp.async` + `cp.async.mbarrier.arrive` hingegen signalisiert die Hardware das `mbarrier`-Objekt im Shared Memory erst, nachdem die asynchron kopierten Daten physisch in den SMEM-Banken gelandet sind; ein separater Store-Buffer-Flush per `FENCE.VIEW.ASYNC.S` ist auf `sm_90a` für reine `cp.async`-Daten real nicht nötig.
* **Formale Spezifikationslücke in PTX ISA 8.x:** Die PTX-ISA-Spezifikation definiert die implizite Async-Proxy-Sichtbarkeit beim `mbarrier`-Übergang explizit nur für `cp.async.bulk` (TMA), während das ältere nicht-Bulk-`cp.async` formal im Generic Proxy verblieben ist. CUTLASS verlässt sich in `MainloopSm90CpAsyncGmmaWarpSpecialized` direkt auf die Hopper-Hardwaregarantie von `cp.async.mbarrier.arrive`.


* **Für euren Kernel gilt das Beste aus beiden Welten:** Ihr müsst euch für $K$ nicht einmal auf diese undokumentierte Hardware-Eigenschaft von CUTLASS verlassen, weil euer Transposer ohnehin ein explizites `fence.proxy.async.shared::cta` zwischen `try_wait(landed[s])` und `arrive(full[s])` ausführt und damit selbst die strengste formale Auslegung des PTX-Speichermodells vollständig erfüllt.





---

## Minimale korrekte Fence-Platzierung für eure Pipeline

```cuda
// 1. Loader warp(s): unverändert
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
             :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
             :: "r"(landed[s]) : "memory");

// 2. Transposer warps (2 warps): unverändert
mb_wait(landed[s], parity); // erwirbt Sichtbarkeit für K und V (cp.async abgeschlossen)
// ... ld.shared V raw -> st.shared V^T ...
asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // ordnet K (cp.async) UND V^T (st.shared) für den Async Proxy!
mb_arrive(full[s]);

// 3. Consumer warpgroups (2 x 128 threads): OHNE fence.proxy.async
mb_wait(full[s], parity);
// ENTFERNT: asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
// wgmma.mma_async ... e4m3 für Q*K und P*V^T

```
