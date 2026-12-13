import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PANE } from "../gen/ids";
import { Field } from "./Field";
import { Item, List } from "./List";
import { Meter } from "./Meter";
import { Pane } from "./Pane";
import { Row, Rows } from "./Rows";
import { Fold, Ruled } from "./Ruled";
import { Stepper } from "./Stepper";
import { Table } from "./Table";
import { TextButton } from "./TextButton";
import { parseTip, tip } from "./tip";
import { Title } from "./Title";
import { Toggle } from "./Toggle";
import { px, vars } from "./vars";

afterEach(cleanup);

describe("controls", () => {
  it("a stepper: click and wheel up are more, right click and wheel down are less, the arrows too", async () => {
    const step = vi.fn();
    const user = userEvent.setup();
    render(<Stepper name="temp" value="0.7" label="Temperature" tip="action:x" atMin onStep={step} />);
    const control = screen.getByRole("spinbutton", { name: "Temperature" });
    expect(control.getAttribute("aria-valuetext")).toBe("0.7");
    expect(control.dataset.tip).toBe("action:x");
    await user.click(control);
    fireEvent.contextMenu(control);
    fireEvent.wheel(control, { deltaY: -1 });
    fireEvent.wheel(control, { deltaY: 1 });
    await user.click(within(control).getByRole("button", { name: "more" }));
    control.focus();
    await user.keyboard("{ArrowUp}{ArrowDown}+-");
    expect(step.mock.calls.map((c) => c[0])).toEqual([1, -1, 1, -1, 1, 1, -1, 1, -1]);
    // at its lower end the arrow does nothing
    expect((within(control).getByRole("button", { name: "less" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("a toggle is a switch when it is on or off", async () => {
    const toggle = vi.fn();
    const user = userEvent.setup();
    const { rerender } = render(<Toggle name="pace" value="off" label="Pace output" checked={false} onToggle={toggle} />);
    const control = screen.getByRole("switch", { name: "Pace output" });
    expect(control.getAttribute("aria-checked")).toBe("false");
    await user.click(control);
    control.focus();
    await user.keyboard("{Enter}");
    fireEvent.contextMenu(control);
    expect(toggle.mock.calls.map((c) => c[0])).toEqual([1, 1, -1]);
    rerender(<Toggle name="precision" value="FP32" label="Precision" onToggle={toggle} />);
    expect(screen.getByRole("button", { name: "Precision" }).getAttribute("aria-valuetext")).toBe("FP32");
  });

  it("a text button acts and leaves the keyboard in its pane", async () => {
    const press = vi.fn();
    const user = userEvent.setup();
    render(
      <Pane id={PANE.output} label="Output" first>
        <Title name="Output" meta="tiny" actions={<TextButton onPress={press} on>+ good</TextButton>} />
        <TextButton onPress={press} disabled>
          off
        </TextButton>
      </Pane>,
    );
    const pane = screen.getByLabelText("Output");
    expect(pane.dataset.pane).toBe("output");
    expect(pane.hasAttribute("data-first")).toBe(true);
    await user.click(screen.getByRole("button", { name: "+ good" }));
    expect(press).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(pane);
    expect(screen.getByRole("button", { name: "+ good" }).className).toBe("btn is-on");
    await user.click(screen.getByRole("button", { name: "off" }));
    expect(press).toHaveBeenCalledTimes(1);
  });

  it("a field commits on Enter and gives the keyboard back to its pane on Esc", async () => {
    const commit = vi.fn();
    const cancel = vi.fn();
    const change = vi.fn();
    const user = userEvent.setup();
    render(
      <Pane id={PANE.prompt} label="Prompt">
        <Field label="Prompt" value="The Wired" rows={3} onChange={change} onCommit={commit} onCancel={cancel} />
        <Field label="Name" value="" ui onChange={change} />
      </Pane>,
    );
    const field = screen.getByRole("textbox", { name: "Prompt" });
    expect(field.tagName).toBe("TEXTAREA");
    expect(screen.getByRole("textbox", { name: "Name" }).className).toBe("field ui");
    await user.type(field, "x{Shift>}{Enter}{/Shift}");
    expect(commit).not.toHaveBeenCalled();
    await user.keyboard("{Enter}");
    expect(commit).toHaveBeenCalledWith("The Wired");
    await user.keyboard("{Escape}");
    expect(cancel).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(screen.getByLabelText("Prompt", { selector: "section" }));
  });

  it("a list has one cursor row; a table marks its sorted column and its cursor row", async () => {
    const select = vi.fn();
    const open = vi.fn();
    const menu = vi.fn();
    const sort = vi.fn();
    const user = userEvent.setup();
    render(
      <>
        <List label="Models">
          <Item selected tip="model:a" onSelect={() => select("a")} onOpen={() => open("a")} onMenu={() => menu("a")}>
            <span>A {"<b>"}</span>
          </Item>
          <Item disabled onSelect={() => select("b")}>
            B
          </Item>
        </List>
        <Table label="Results" columns={[{ key: "model", label: "model" }, { key: "ce", label: "CE", num: true, edge: true }]} rows={[{ key: "r1", cells: ["tiny", "6.2"] }, { key: "r2", cells: ["moe", "6.1"] }]} selected="r2" sort={{ key: "ce", descending: false }} onSort={sort} onSelect={select} />
      </>,
    );
    const options = screen.getAllByRole("option");
    expect(options.map((o) => o.getAttribute("aria-selected"))).toEqual(["true", "false"]);
    expect(options[1]?.getAttribute("aria-disabled")).toBe("true");
    expect(options[0]?.textContent).toBe("A <b>");
    await user.dblClick(options[0]!);
    fireEvent.contextMenu(options[0]!);
    expect(open).toHaveBeenCalledWith("a");
    expect(menu).toHaveBeenCalledWith("a");
    const heads = screen.getAllByRole("columnheader");
    expect(heads.map((h) => h.getAttribute("aria-sort"))).toEqual([null, "ascending"]);
    expect(heads[1]?.className).toBe("num group-edge");
    await user.click(heads[0]!);
    expect(sort).toHaveBeenCalledWith("model");
    const rows = screen.getAllByRole("row").slice(1);
    expect(rows.map((r) => r.getAttribute("aria-selected"))).toEqual(["false", "true"]);
    await user.click(rows[0]!);
    expect(select).toHaveBeenLastCalledWith("r1");
  });

  it("a meter's length is a custom property and nothing else is set", () => {
    render(
      <>
        <Meter label="ctx" fraction={0.25} value="128 of 512" tone="n64" text="128 of 512 tokens" />
        <Meter fraction={7} />
        <Rows>
          <Row label="id" mono>
            tiny
          </Row>
        </Rows>
        <Ruled name="Detail" meta="1" tail="x" sub />
        <Fold name="Memory" open={false} onToggle={() => undefined} />
      </>,
    );
    const [first, second] = screen.getAllByRole("meter");
    expect(first?.querySelector<HTMLElement>(".track")?.style.getPropertyValue("--v")).toBe("0.25");
    expect(first?.querySelector<HTMLElement>(".track")?.getAttribute("style")).toBe("--v: 0.25;");
    expect(first?.dataset.tone).toBe("n64");
    expect(second?.getAttribute("aria-valuenow")).toBe("1");
    expect(screen.getByText("tiny").className).toBe("mono");
    expect(screen.getByText("Detail").closest(".ruled")?.className).toBe("ruled sub");
    expect(screen.getByRole("button", { name: "Memory" }).getAttribute("aria-expanded")).toBe("false");
    expect(vars({ "--x": px(3.6), "--y": null, "--z": undefined })).toEqual({ "--x": "4px" });
  });

  it("a tip names what it is about", () => {
    expect(parseTip(tip.text("Models", "a|b: c"))).toEqual({ kind: "text", id: "Models|a|b: c" });
    expect(parseTip(tip.model("a:b"))).toEqual({ kind: "model", id: "a:b" });
    expect(parseTip("plain")).toEqual({ kind: "", id: "plain" });
  });
});
