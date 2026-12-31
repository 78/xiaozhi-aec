set(XZ_AEC_SRCS
    "src/xz_aec.cc"
)

if(ESP_PLATFORM)
    idf_component_register(
        SRCS ${XZ_AEC_SRCS}
        INCLUDE_DIRS "include"
        PRIV_REQUIRES espressif__dl_fft
    )
    target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -fno-math-errno -ffast-math)
else()
    cmake_minimum_required(VERSION 3.16)
    project(xiaozhi_aec VERSION 0.1.1 LANGUAGES CXX C)

    add_library(xiaozhi_aec STATIC ${XZ_AEC_SRCS})
    target_include_directories(xiaozhi_aec PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(xiaozhi_aec PUBLIC cxx_std_17)
    target_compile_options(xiaozhi_aec PRIVATE -O3 -Wall -Wextra -Werror)
    if(UNIX AND NOT APPLE)
        target_link_libraries(xiaozhi_aec PUBLIC m)
    endif()
endif()
