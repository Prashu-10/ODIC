# CMake generated Testfile for 
# Source directory: /Users/pranjalbharti/alexnet_int8_lowmem
# Build directory: /Users/pranjalbharti/alexnet_int8_lowmem/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(test_planner "/Users/pranjalbharti/alexnet_int8_lowmem/build/test_planner")
set_tests_properties(test_planner PROPERTIES  _BACKTRACE_TRIPLES "/Users/pranjalbharti/alexnet_int8_lowmem/CMakeLists.txt;81;add_test;/Users/pranjalbharti/alexnet_int8_lowmem/CMakeLists.txt;0;")
add_test(test_conv_int8 "/Users/pranjalbharti/alexnet_int8_lowmem/build/test_conv_int8")
set_tests_properties(test_conv_int8 PROPERTIES  _BACKTRACE_TRIPLES "/Users/pranjalbharti/alexnet_int8_lowmem/CMakeLists.txt;85;add_test;/Users/pranjalbharti/alexnet_int8_lowmem/CMakeLists.txt;0;")
add_test(test_alexnet_top1 "/Users/pranjalbharti/alexnet_int8_lowmem/build/test_alexnet_top1")
set_tests_properties(test_alexnet_top1 PROPERTIES  _BACKTRACE_TRIPLES "/Users/pranjalbharti/alexnet_int8_lowmem/CMakeLists.txt;89;add_test;/Users/pranjalbharti/alexnet_int8_lowmem/CMakeLists.txt;0;")
