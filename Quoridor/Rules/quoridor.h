// quoridor.h - Rules engine for Quoridor (9x9 plateforme), independant from the UI.
//
// Representation :
//   hw / vw : bitboards 64 bits of walls (horizontal / vertical) ; bit 0 = top-left, bit 63 = bottom-right
//   key     : incremental hash of the position (for transposition table)
//   pos[2]  : cases of each player (0..80) ; 0 = top-left, 80 = bottom-right
//   wl[2]   : remaining walls for each player (0..10)
//   turn    : player to move
// Internal convention : The player to move is always player 0, and the other player is player 1. The board is rotated accordingly.
//
// Cost = 1 octet : 0..80    Moving pawn, emplacement     (i,j) -> 9*i + j
//                  81..144  Horizontal wall, emplacement (i,j) -> 81 + i*8 + j
//                  145..208 Vertical wall, emplacement   (i,j) -> 145 + i*8 + j
// Wall H (i,j) : Between rows i and    i+1, covers columns j and j+1.
// Wall V (i,j) : Between columns j and j+1, covers rows    i and i+1.

#pragma once