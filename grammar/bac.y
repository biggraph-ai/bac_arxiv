/*
 * BAC surface syntax.
 *
 * An action-free GNU Bison grammar. It is the specification of the BAC surface
 * language, and tools/check-grammar.sh verifies that it is LALR(1), with no
 * shift/reduce or reduce/reduce conflicts. The parser in src/bac/compiler/syntax.py
 * implements the same language by recursive descent; tests/test_compiler.py
 * checks it against the examples.
 *
 * The two-artifact approach (a Bison grammar that proves the syntax is
 * conflict-free, plus a parser that the toolchain uses) follows the Panini
 * repository's docs/grammars/panini-core.y and tools/check-panini-grammar.sh.
 * The language itself is different: Panini describes control-flow graphs with
 * edges and visit limits; BAC describes dataflow graphs whose nodes carry effect
 * classes (Pure, Read, Mutate) and whose edges are data or state dependencies.
 */

%define api.pure full
%define parse.error detailed
%locations

%token IDENT STRING INT DURATION
%token WORKFLOW BUDGET TOKENS CALLS LATENCY RETRY REPAIRS
%token READ FILE AFTER LLM PURE GUARD TERMINAL DIAGNOSTICS
%token WRITE TO USING RECONSTRUCT FROM_STATE BY_CALL COMPENSATE
%token SCENARIO GIVEN FAULT ON EXPECT STATUS SUCCESS RETRIES RUNS TRUE FALSE

%start program

%%

program
    : workflow
    | program workflow
    ;

workflow
    : WORKFLOW IDENT '{' item_list '}'
    ;

item_list
    : %empty
    | item_list item
    ;

item
    : budget_decl
    | RETRY INT ';'
    | REPAIRS INT ';'
    | node_decl
    | scenario_decl
    ;

budget_decl
    : BUDGET budget_entry_list ';'
    ;

budget_entry_list
    : budget_entry
    | budget_entry_list ',' budget_entry
    ;

budget_entry
    : TOKENS INT
    | CALLS INT
    | LATENCY DURATION
    ;

/* ---- nodes: one declaration per node; the keyword fixes the effect class */
node_decl
    : READ IDENT '=' FILE scope_list read_clause_list ';'
    | LLM IDENT arguments ';'
    | PURE IDENT arguments ';'
    | GUARD IDENT arguments guard_clause_list ';'
    | WRITE IDENT arguments TO FILE scope_list USING IDENT write_clause_list ';'
    ;

arguments
    : '(' ')'
    | '(' ident_list ')'
    ;

ident_list
    : IDENT
    | ident_list ',' IDENT
    ;

scope_list
    : STRING
    | scope_list ',' STRING
    ;

read_clause_list
    : %empty
    | read_clause_list AFTER IDENT
    ;

guard_clause_list
    : %empty
    | guard_clause_list TERMINAL
    | guard_clause_list DIAGNOSTICS IDENT
    ;

write_clause_list
    : %empty
    | write_clause_list RECONSTRUCT FROM_STATE
    | write_clause_list RECONSTRUCT BY_CALL
    | write_clause_list COMPENSATE USING IDENT
    ;

/* ---- scenarios: executable checks, run against the reference runtime */
scenario_decl
    : SCENARIO STRING '{' scenario_item_list '}'
    ;

scenario_item_list
    : %empty
    | scenario_item_list scenario_item
    ;

scenario_item
    : GIVEN FILE STRING '=' STRING ';'
    | FAULT IDENT ON IDENT ';'
    | EXPECT expectation ';'
    ;

expectation
    : STATUS IDENT
    | SUCCESS TRUE
    | SUCCESS FALSE
    | CALLS INT
    | REPAIRS INT
    | RETRIES INT
    | RUNS IDENT INT
    ;

%%
