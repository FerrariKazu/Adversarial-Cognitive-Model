// Visual Components Library — RHAN-ATLAS Documentation Portal
// Reusable components for technical diagrams, mathematical visualizations, and component tables

export {
  ComponentTable,
  type ComponentTableProps,
  type ComponentTableRow,
} from "./ComponentTable";

export {
  ArchitectureDiagram,
  type ArchitectureDiagramProps,
  SUBSYSTEM_COLORS,
  getSubsystemColor,
} from "./ArchitectureDiagram";

export {
  MathVisualization,
  type MathVisualizationProps,
  RHAN_MATH,
} from "./MathVisualization";

export {
  DataFlowDiagram,
  type DataFlowDiagramProps,
  type DataFlowNode,
  type DataFlowEdge,
  STANDARD_NODES,
} from "./DataFlowDiagram";

export {
  SequenceDiagram,
  type SequenceDiagramProps,
  type SequenceParticipant,
  type SequenceMessage,
  STANDARD_PARTICIPANTS,
  PIPELINE_MESSAGES,
} from "./SequenceDiagram";

export { NaturalSvgFrame } from "./NaturalSvg";