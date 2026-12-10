static bool ui_load_setup(const Rules& rules,const std::string& cells,const std::string& turn,
                          const std::string& red,const std::string& black,uint64_t seed,
                          std::unique_ptr<TrueState>& target,std::string& error) {
  const auto old=ui_setup::context;
  try {
    ui_setup::Context next;next.active=true;
    if(cells.size()!=90||(turn!="red"&&turn!="black"))throw std::invalid_argument("board_or_turn");
    next.side=turn=="red"?Player::RED:Player::BLACK;
    std::array<std::array<int,PT_COUNT>,2> shown{};
    const int types[]={0,1,2,3,4,6};
    for(int k=0;k<2;++k){const auto& text=k?black:red;
      if(text.size()!=6)throw std::invalid_argument("pool_format");
      for(int i=0;i<6;++i){if(text[i]<'0'||text[i]>'5')throw std::invalid_argument("pool_count");next.pool[k][types[i]]=text[i]-'0';}
    }
    for(int sq=0;sq<90;++sq){const char c=cells[sq];next.cells[sq]=c;if(c=='.')continue;
      if(std::string("RNCBAKPXrncbaKpxk").find(c)==std::string::npos)throw std::invalid_argument("piece_character");
      const auto p=pos_from_index(sq);const int k=ui_setup::owner(c);const auto side=k?Player::BLACK:Player::RED;
      if(c=='X'||c=='x'){
        const auto fake=rules.fake_type(side,p);
        if(fake==PieceType::NONE||fake==PieceType::K)throw std::invalid_argument("dark_must_stay_at_start");
        next.darks[k].push_back(p);
      }else{
        const auto type=piece_type_from_char(c);++shown[k][pidx(type)];
        if(type==PieceType::K&&!rules.in_palace(side,p))throw std::invalid_argument("king_outside_palace");
      }
    }
    for(int k=0;k<2;++k){
      if(shown[k][pidx(PieceType::K)]!=1)throw std::invalid_argument("one_king_each");
      int total=0;
      for(int t:types){if(shown[k][t]+next.pool[k][t]>rules.spec().dark_pool[t])throw std::invalid_argument("piece_count_exceeds_set");total+=next.pool[k][t];}
      if(total!=int(next.darks[k].size()))throw std::invalid_argument("pool_dark_count_mismatch");
    }
    ui_setup::context=next;
    auto candidate=std::make_unique<TrueState>(rules);candidate->init_random(seed);
    if(rules.flying_general(candidate->board()))throw std::invalid_argument("facing_kings");
    if(rules.in_check(candidate->board(),other(next.side)))throw std::invalid_argument("nonmoving_king_in_check");
    candidate->reevaluate_terminal();target=std::move(candidate);return true;
  }catch(const std::exception& e){ui_setup::context=old;error=e.what();return false;}
}
