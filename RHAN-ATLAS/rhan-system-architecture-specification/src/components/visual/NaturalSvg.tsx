import type { ReactNode } from "react";

/**
 * Frame a hand-authored SVG so it never renders below its natural size.
 *
 * An SVG with a `viewBox` scales all of its content — text included — by
 * `renderedWidth / viewBoxWidth`. When such a figure is squeezed into a narrow
 * column, 11 px labels become about 5 px and are unreadable. This frame keeps
 * the drawing at least 1:1 (one user unit is one CSS pixel) and lets the
 * container scroll horizontally instead of shrinking the labels.
 *
 * On a wide screen the drawing still grows to fill the column, because the
 * wrapper is `width: 100%` and only the `min-width` pins the floor.
 */
export function NaturalSvgFrame({
  naturalWidth,
  children,
}: {
  naturalWidth: number;
  children: ReactNode;
}) {
  return (
    <div className="w-full overflow-x-auto" data-natural-svg="">
      <div style={{ minWidth: naturalWidth }}>{children}</div>
    </div>
  );
}
