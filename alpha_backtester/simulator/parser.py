# simulator/parser.py
import re
from typing import Any, Dict, List, Union
from dataclasses import dataclass

@dataclass
class Node:
    """Represents a node in the expression tree."""
    op: str  # Operator name or 'literal' or 'column'
    args: List[Union['Node', Any]]  # Child nodes or literal values
    
    def __repr__(self):
        if self.op in ('literal', 'column'):
            return f"{self.op}({self.args[0]})"
        return f"{self.op}({', '.join(str(a) for a in self.args)})"


class AlphaParser:
    """
    Parses alpha expression strings into executable trees.
    
    Supports:
    - Operators: function(arg1, arg2, ...)
    - Literals: numbers (int/float)
    - Columns: column names from data
    - Nested expressions: rank(close/open)
    - Arithmetic: +, -, *, /, **
    - Parentheses for grouping
    
    Examples:
        "close"
        "rank(close)"
        "rank(close/open)"
        "ts_mean(close, 10)"
        "cs_demean(close/ts_mean(close, 20))"
        "rank(close) - rank(open)"
    """
    
    def __init__(self):
        # Token patterns
        self.patterns = [
            ('NUMBER', r'\d+\.?\d*'),
            ('NAME', r'[a-zA-Z_][a-zA-Z0-9_]*'),
            ('LPAREN', r'\('),
            ('RPAREN', r'\)'),
            ('COMMA', r','),
            ('PLUS', r'\+'),
            ('MINUS', r'-'),
            ('MULT', r'\*'),
            ('DIV', r'/'),
            ('POW', r'\*\*'),
            ('WHITESPACE', r'\s+'),
        ]
        self.token_re = re.compile('|'.join(f'(?P<{name}>{pattern})' for name, pattern in self.patterns))
        
    def tokenize(self, expression: str) -> List[tuple]:
        """Convert expression string into tokens."""
        tokens = []
        for match in self.token_re.finditer(expression):
            kind = match.lastgroup
            value = match.group()
            if kind == 'WHITESPACE':
                continue
            tokens.append((kind, value))
        return tokens
    
    def parse(self, expression: str) -> Node:
        """Parse an expression string into an AST."""
        tokens = self.tokenize(expression)
        self.tokens = tokens
        self.pos = 0
        return self.parse_expr()
    
    def current_token(self):
        """Get current token without consuming."""
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None
    
    def consume(self, expected_type=None):
        """Consume and return current token."""
        token = self.current_token()
        if token is None:
            raise SyntaxError("Unexpected end of expression")
        if expected_type and token[0] != expected_type:
            raise SyntaxError(f"Expected {expected_type}, got {token[0]}")
        self.pos += 1
        return token
    
    def parse_expr(self):
        """Parse expression with operator precedence."""
        return self.parse_additive()
    
    def parse_additive(self):
        """Parse addition and subtraction."""
        left = self.parse_multiplicative()
        
        while self.current_token() and self.current_token()[0] in ('PLUS', 'MINUS'):
            op_token = self.consume()
            right = self.parse_multiplicative()
            op_name = 'math_add' if op_token[0] == 'PLUS' else 'math_sub'
            left = Node(op=op_name, args=[left, right])
        
        return left
    
    def parse_multiplicative(self):
        """Parse multiplication and division."""
        left = self.parse_power()
        
        while self.current_token() and self.current_token()[0] in ('MULT', 'DIV'):
            op_token = self.consume()
            right = self.parse_power()
            op_name = 'math_mult' if op_token[0] == 'MULT' else 'math_div'
            left = Node(op=op_name, args=[left, right])
        
        return left
    
    def parse_power(self):
        """Parse power operator."""
        left = self.parse_unary()
        
        if self.current_token() and self.current_token()[0] == 'POW':
            self.consume('POW')
            right = self.parse_power()  # Right associative
            left = Node(op='math_pow', args=[left, right])
        
        return left
    
    def parse_unary(self):
        """Parse unary operators."""
        token = self.current_token()
        
        if token and token[0] == 'MINUS':
            self.consume('MINUS')
            operand = self.parse_unary()
            return Node(op='math_neg', args=[operand])
        
        return self.parse_primary()
    
    def parse_primary(self):
        """Parse primary expressions (functions, literals, columns, parentheses)."""
        token = self.current_token()
        
        if token is None:
            raise SyntaxError("Unexpected end of expression")
        
        # Parenthesized expression
        if token[0] == 'LPAREN':
            self.consume('LPAREN')
            expr = self.parse_expr()
            self.consume('RPAREN')
            return expr
        
        # Number literal
        if token[0] == 'NUMBER':
            value = self.consume('NUMBER')[1]
            # Convert to int or float
            num = int(value) if '.' not in value else float(value)
            return Node(op='literal', args=[num])
        
        # Function call or column name
        if token[0] == 'NAME':
            name = self.consume('NAME')[1]
            
            # Check if it's a function call
            if self.current_token() and self.current_token()[0] == 'LPAREN':
                self.consume('LPAREN')
                
                # Parse arguments
                args = []
                if self.current_token() and self.current_token()[0] != 'RPAREN':
                    args.append(self.parse_expr())
                    
                    while self.current_token() and self.current_token()[0] == 'COMMA':
                        self.consume('COMMA')
                        args.append(self.parse_expr())
                
                self.consume('RPAREN')
                return Node(op=name, args=args)
            else:
                # It's a column reference
                return Node(op='column', args=[name])
        
        raise SyntaxError(f"Unexpected token: {token}")


def print_tree(node: Node, indent: int = 0) -> str:
    """Pretty print the expression tree for debugging."""
    prefix = "  " * indent
    
    if node.op in ('literal', 'column'):
        return f"{prefix}{node.op}: {node.args[0]}\n"
    
    result = f"{prefix}{node.op}(\n"
    for arg in node.args:
        if isinstance(arg, Node):
            result += print_tree(arg, indent + 1)
        else:
            result += f"{prefix}  literal: {arg}\n"
    result += f"{prefix})\n"
    return result


# Testing
if __name__ == "__main__":
    parser = AlphaParser()
    
    test_cases = [
        "close",
        "rank(close)",
        "close/open",
        "rank(close/open)",
        "ts_mean(close, 10)",
        "cs_demean(close/ts_mean(close, 20))",
        "rank(close) - rank(open)",
        "-close",
        "close + open * 2",
        "ts_corr(close, open, 20)",
    ]
    
    for expr in test_cases:
        print(f"\nExpression: {expr}")
        try:
            tree = parser.parse(expr)
            print(print_tree(tree))
        except Exception as e:
            print(f"Error: {e}")
