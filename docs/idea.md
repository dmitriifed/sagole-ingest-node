# The structure idea

Notes towards a structural / graph view of the documents, for the write-up and a
possible capstone. Draft — to develop.

## The observation
Each HTML file is one rendered view of a document that has structure: an HTML
table is a tree (the DOM), and each statement has a characteristic shape — a
balance sheet is two reconciling sides with nested subtotals, a cash flow is
three stacked blocks, an income statement is a waterfall to a bottom line. That
shape is signal the bag-of-words discards, and it matches how Sagole frames
documents (graphs, with the HTML as one view).

![A filing as an element graph; each HTML file is one view](assets/filing-as-graph.svg)

## Load-bearing vs metaphor
- Load-bearing for layout tasks, not for this classifier: the documents carry
  structure and each has a shape, but text saturates the known-class task and
  structural shape is shared with the OOD class (both are HTML financial tables).
  Structure earns its place in layout analysis and table-structure recognition;
  it is not exploitable for statement classification where text already wins.
- Metaphor, handle with care: "a 3D body projected from a graph". There is no
  literal third spatial axis, and the tables are not projections of a solid. The
  real object is the document/element graph, not a Euclidean body. Use the
  metaphor as a source of features, not as a model to build.

## Translation for the assignment
Structural features were implemented and tested (see CHANGELOG for the ablation).
Text features already saturate the known-class task (99.4% GroupKFold accuracy
without structure) and table shape — rows, columns, numeric density, subtotal
counts — is shared with the out-of-distribution documents: both real statements
and Others are HTML financial tables. Adding structure pulled Others toward the
training manifold, costing 10.7 pp on Others rejection. Structure earns its
place where shape is the explicit target (layout analysis, table-structure
recognition), not here where text already wins.

## Capstone direction
Document layout analysis, table-structure recognition, graph-based document
representation. Where "a document as a graph you read views off" becomes a real
research thread, connected to Sagole's layout automation.

## Grasshopper analogy (keep the useful half)
Apt where it is "generative structure -> rendered views": the data tree is the
real object, the panels are what you see. Diverges where "body in Rhino space"
is taken literally — there the geometry is the output you care about; here the
output is the document's type and meaning, and structure is the means to read it.

## To develop
- [ ] 
