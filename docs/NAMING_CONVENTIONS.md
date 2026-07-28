# Naming Conventions

## Public identifiers

- Paper method name: `PC²-AD`
- Repository name: `PC2-AD`

## Public naming rules

Historical engineering identifiers must not appear in public:

- file or directory names;
- configuration keys;
- default logs;
- result paths;
- documentation examples;
- command-line interfaces.

Historical checkpoints and implementations must remain compatible through explicit:

- checkpoint registries;
- configuration mappings;
- path adapters;
- field-name adapters;
- isolated compatibility modules.

Blind global replacement of historical source code or checkpoint references is prohibited.
