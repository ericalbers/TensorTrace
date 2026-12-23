"""3D scene package (implementation phases 6, 8).

Modules planned in ARCHITECTURE.md Appendix A.1:
  scene_graph.py   spheres, arcs, layer planes
  render.py        PyVista rendering and camera
  picking.py       pickable objects -> selection events
  diff.py          diff view and branch comparison overlay (Part II section 14)

The scene consumes :class:`~tensortrace.exec.events.StepEvent` and never
imports the executor directly.
"""
