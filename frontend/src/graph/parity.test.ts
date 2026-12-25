/** The Python registry and round-trip tests read the same shared files. */
import { expect, it } from 'vitest';
import exampleGraphs from '../../../shared/example-graphs.json';
import nodeSpecs from '../../../shared/node-specs.json';
import { EXAMPLES } from './examples';
import { NODE_TYPE_SPECS } from './nodeRegistry';

it('keeps the node registry equal to shared/node-specs.json', () => {
  const specs = Object.fromEntries(
    Object.values(NODE_TYPE_SPECS).map((spec) => [
      spec.id,
      {
        allowIncoming: spec.allowIncoming,
        allowOutgoing: spec.allowOutgoing,
        params: spec.params.map((param) => ({
          key: param.key,
          kind: param.kind,
          default: param.defaultValue,
          min: param.min ?? null,
          max: param.max ?? null,
        })),
      },
    ]),
  );
  expect(specs).toEqual(nodeSpecs);
});

it('keeps the bundled examples equal to shared/example-graphs.json', () => {
  const documents = Object.fromEntries(
    EXAMPLES.map((example) => [example.key, example.document]),
  );
  expect(documents).toEqual(exampleGraphs);
});
